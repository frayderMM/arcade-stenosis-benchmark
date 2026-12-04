"""Limpieza de etiquetas de ARCADE-stenosis (solo train y val; el test NO se toca).

Uso (con el Python del sistema, que tiene imagehash, igual que audit_splits.py):
    python code/clean_data.py

Pasos:
 1. Secuencias: pHash (imagehash, 64 bits) sobre train+val; pares con distancia <= GROUP_THR se unen (union-find).
    Los grupos sirven para el CV agrupado de E3 (una secuencia nunca queda repartida entre folds).
 2. Registro de pares con distancia <= PAIR_THR: afín por ECC (de B hacia A); se acepta si la correlación tras
    alinear es >= ECC_MIN.
 3. Consistencia: una lesión de A está "confirmada" si toca la máscara de B alineada (dilatada DIL px); si no, falta en B.
 4. Correcciones:
    - imagen idéntica (pHash 0 y diferencia media < IDENT_MAD): unión de máscaras;
    - pares registrados y muy cercanos (pHash <= PROP_PHASH, MAD <= PROP_MAD, ECC >= PROP_ECC): se propaga a B la
      lesión de A que falta en B (y al revés). Las imágenes con bordes negros dan falsos pares con pHash 6-8, por eso
      el umbral es estricto;
    - si ECC < ALIGNED_ECC, se rechaza una lesión propagada a menos de NEAR_PX px de una lesión existente (suele ser la
      misma lesión desplazada por el movimiento cardíaco); con ECC >= ALIGNED_ECC los fotogramas están alineados;
    - una lesión propagada solo se acepta si cae sobre un vaso (intensidad media dentro < percentil 40 de la imagen).
    - máscaras vacías que no se pudieron completar: se listan para excluir.
Salida:
  WORK/data/stenosis_clean/{train,val}/{images.npy,masks.npy,ids.json}   (mismo orden que el original)
  results/data_cleaning/{report.json, actions.csv, groups.json, exclude.json, fig_*.png}
"""
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("PAPER03_WORK", Path.home() / "paper03_work"))
SRC, DST = WORK / "data" / "stenosis", WORK / "data" / "stenosis_clean"
PNG = ROOT / "arcade" / "arcade" / "stenosis"
OUT = ROOT / "results" / "data_cleaning"
GROUP_THR, PAIR_THR, ECC_MIN, IDENT_MAD, DIL = 10, 8, 0.90, 2.0, 7
# Exclusiones manuales tras revisión visual (docs/06_analisis_errores.md, 2026-12-03): errores de etiquetado evidentes.
MANUAL_EXCLUDE = {
    "train/481.png": "polígono sobre un cable o catéter (hay un dispositivo implantado), no sobre una arteria coronaria",
    "train/110.png": "polígono desplazado al lado del vaso, no sobre él",
}
PROP_PHASH, PROP_MAD, PROP_ECC, NEAR_PX, ALIGNED_ECC = 4, 10.0, 0.97, 40, 0.99  # propagación solo entre fotogramas muy cercanos
SPLITS = ("train", "val")


def load():
    imgs, masks, keys = [], [], []
    for s in SPLITS:
        ids = json.loads((SRC / s / "ids.json").read_text())
        imgs.append(np.load(SRC / s / "images.npy"))
        masks.append(np.load(SRC / s / "masks.npy").astype(np.uint8))
        keys += [f"{s}/{n}" for n in ids]
    return np.concatenate(imgs), np.concatenate(masks), keys


def hashes(keys):
    ph, md5 = [], []
    for k in keys:
        s, n = k.split("/")
        p = PNG / s / "images" / n
        ph.append(np.array(imagehash.phash(Image.open(p)).hash).flatten())
        md5.append(hashlib.md5(p.read_bytes()).hexdigest())
    return np.array(ph), md5


def groups_from(D, thr):
    parent = list(range(len(D)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(D <= thr, 1))):
        parent[find(i)] = find(j)
    return [find(i) for i in range(len(D))]


def register(a, b):
    """Afín de b hacia a (warp tal que b(warp(x)) ~ a(x)) a 256 px; devuelve (warp a 512, corr) o (None, corr)."""
    A = cv2.GaussianBlur(cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (5, 5), 0)
    B = cv2.GaussianBlur(cv2.resize(b, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (5, 5), 0)
    w = np.eye(2, 3, dtype=np.float32)
    try:
        corr, w = cv2.findTransformECC(A, B, w, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:
        return None, 0.0
    w[:, 2] *= 2  # traslación a 512 px
    return w, float(corr)


def warp_to_a(m_b, w):
    return cv2.warpAffine(m_b, w, (512, 512), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP)


def warp_to_b(m_a, w):
    return cv2.warpAffine(m_a, w, (512, 512), flags=cv2.INTER_NEAREST)


def lesions(m):
    n, lab = cv2.connectedComponents(m, connectivity=8)
    return [(lab == k).astype(np.uint8) for k in range(1, n)]


def missing_in_other(m_src, m_other_aligned):
    """Lesiones de m_src que no tocan la máscara (alineada) de la otra imagen."""
    other = cv2.dilate(m_other_aligned, np.ones((DIL, DIL), np.uint8))
    return [l for l in lesions(m_src) if not (l & other).any()]


def near_existing(les, m):
    return bool((cv2.dilate(m, np.ones((2 * NEAR_PX + 1, 2 * NEAR_PX + 1), np.uint8)) & les).any())


def on_vessel(img, les):
    return img[les.astype(bool)].mean() < np.percentile(img, 40)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    imgs, masks, keys = load()
    orig = masks.copy()
    ph, md5 = hashes(keys)
    D = (ph[:, None] != ph[None]).sum(-1)
    g = groups_from(D, GROUP_THR)
    actions, pair_log = [], []

    def act(kind, key, detail, area=0):
        actions.append({"action": kind, "image": key, "detail": detail, "area": int(area)})

    for i, j in zip(*np.nonzero(np.triu(D <= PAIR_THR, 1))):
        a, b = imgs[i], imgs[j]
        mad = float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())
        if md5[i] == md5[j] or (D[i, j] == 0 and mad < IDENT_MAD):
            u = orig[i] | orig[j]
            for k in (i, j):
                if (u != masks[k]).any() and (u & ~orig[k]).sum():
                    act("union_identical", keys[k], f"unión con {keys[j if k == i else i]} (md5 igual={md5[i] == md5[j]}, MAD={mad:.2f})",
                        (u & ~orig[k]).sum())
                    masks[k] |= u
            pair_log.append({"a": keys[i], "b": keys[j], "phash": int(D[i, j]), "kind": "identical", "mad": mad})
            continue
        w, corr = register(a, b)
        rec = {"a": keys[i], "b": keys[j], "phash": int(D[i, j]), "ecc": corr, "mad": mad}
        if w is None or corr < ECC_MIN:
            rec["kind"] = "not_registered"
            pair_log.append(rec)
            continue
        miss_b = missing_in_other(orig[i], warp_to_a(orig[j], w))  # lesiones de A ausentes en B
        miss_a = missing_in_other(orig[j], warp_to_b(orig[i], w))  # lesiones de B ausentes en A (en coords de B)
        rec.update(kind="consistent" if not (miss_a or miss_b) else "inconsistent", only_a=len(miss_b), only_b=len(miss_a))
        close = D[i, j] <= PROP_PHASH and mad <= PROP_MAD and corr >= PROP_ECC
        if not close:
            for k, n in ((j, len(miss_b)), (i, len(miss_a))):
                for _ in range(n):
                    act("inconsistent_not_propagated", keys[k], f"par {keys[i]}~{keys[j]} pHash {D[i, j]} MAD {mad:.1f} ECC {corr:.3f}")
            pair_log.append(rec)
            continue
        for les in miss_b:
            l_b = warp_to_b(les, w)
            if l_b.sum() > 50 and on_vessel(b, l_b) and (corr >= ALIGNED_ECC or not near_existing(l_b, orig[j])):
                masks[j] |= l_b
                act("propagated", keys[j], f"desde {keys[i]} (ECC {corr:.3f})", l_b.sum())
            else:
                act("propagation_rejected", keys[j], f"desde {keys[i]} (fuera de vaso, muy pequeña o junto a una lesión existente)", l_b.sum())
        for les in miss_a:
            l_a = warp_to_a(les, w)
            if l_a.sum() > 50 and on_vessel(a, l_a) and (corr >= ALIGNED_ECC or not near_existing(l_a, orig[i])):
                masks[i] |= l_a
                act("propagated", keys[i], f"desde {keys[j]} (ECC {corr:.3f})", l_a.sum())
            else:
                act("propagation_rejected", keys[i], f"desde {keys[j]} (fuera de vaso, muy pequeña o junto a una lesión existente)", l_a.sum())
        pair_log.append(rec)

    exclude = [k for k, m in zip(keys, masks) if m.sum() == 0]
    for k in exclude:
        act("exclude_empty", k, "máscara vacía sin corrección posible")
    # duplicados exactos dentro del mismo split: se conserva el primero
    seen = {}
    for k, h in zip(keys, md5):
        s = k.split("/")[0]
        if (s, h) in seen:
            exclude.append(k)
            act("exclude_exact_dup", k, f"md5 idéntico a {seen[(s, h)]} (máscaras ya unidas)")
        else:
            seen[(s, h)] = k
    for k, why in MANUAL_EXCLUDE.items():
        exclude.append(k)
        act("exclude_manual", k, why)

    # guardar
    off = 0
    for s in SPLITS:
        ids = json.loads((SRC / s / "ids.json").read_text())
        (DST / s).mkdir(parents=True, exist_ok=True)
        np.save(DST / s / "images.npy", imgs[off:off + len(ids)])
        np.save(DST / s / "masks.npy", masks[off:off + len(ids)].astype(bool))
        (DST / s / "ids.json").write_text(json.dumps(ids))
        off += len(ids)
    grp = {}
    for k, r in zip(keys, g):
        grp.setdefault(int(r), []).append(k)
    groups = sorted(grp.values(), key=len, reverse=True)
    (OUT / "groups.json").write_text(json.dumps(groups, indent=0))
    (OUT / "exclude.json").write_text(json.dumps(sorted(set(exclude)), indent=1))
    with open(OUT / "actions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["action", "image", "detail", "area"])
        w.writeheader()
        w.writerows(actions)
    sizes = [len(x) for x in groups]
    changed = [k for k, a, b in zip(keys, orig, masks) if (a != b).any()]
    kinds = [p["kind"] for p in pair_log]
    report = {
        "params": {"GROUP_THR": GROUP_THR, "PAIR_THR": PAIR_THR, "ECC_MIN": ECC_MIN, "IDENT_MAD": IDENT_MAD, "DIL": DIL,
                   "PROP_PHASH": PROP_PHASH, "PROP_MAD": PROP_MAD, "PROP_ECC": PROP_ECC, "NEAR_PX": NEAR_PX, "ALIGNED_ECC": ALIGNED_ECC},
        "n_images": len(keys), "n_groups": len(groups), "groups_size_gt1": sum(s > 1 for s in sizes),
        "images_in_multi_groups": sum(s for s in sizes if s > 1), "largest_group": max(sizes),
        "groups_mixing_train_val": sum(len({k.split('/')[0] for k in x}) > 1 for x in groups),
        "pairs": {k: kinds.count(k) for k in sorted(set(kinds))},
        "actions": {k: sum(a["action"] == k for a in actions) for k in sorted({a["action"] for a in actions})},
        "images_with_changed_mask": {"train": sum(c.startswith("train") for c in changed), "val": sum(c.startswith("val") for c in changed)},
        "pixels_added": int((masks.astype(int) - orig).clip(0).sum()), "exclude": sorted(set(exclude)),
        "pair_log": pair_log,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "pair_log"}, indent=1, ensure_ascii=False))
    figures(imgs, orig, masks, keys, changed)


def figures(imgs, orig, masks, keys, changed, per_page=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for p in range(0, len(changed), per_page):
        sel = changed[p:p + per_page]
        fig, ax = plt.subplots(len(sel), 2, figsize=(8, 4 * len(sel)), squeeze=False)
        for r, k in enumerate(sel):
            i = keys.index(k)
            for c, (m, t) in enumerate(((orig[i], "original"), (masks[i], "limpia"))):
                rgb = np.dstack([imgs[i]] * 3).copy()
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(rgb, cs, -1, (0, 255, 0) if c == 0 else (255, 160, 0), 2)
                ax[r, c].imshow(rgb)
                ax[r, c].set_title(f"{k} {t} ({int(m.sum())} px)")
                ax[r, c].axis("off")
        fig.tight_layout()
        fig.savefig(OUT / f"fig_cambios_{p // per_page + 1:02d}.png", dpi=60)
        plt.close(fig)


if __name__ == "__main__":
    main()
