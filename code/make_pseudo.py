"""E3b: pseudoetiquetas de estenosis sobre las imágenes de la tarea `syntax` (enfoque tipo SSASS), sin fugas.

Uso local (requiere los modelos E3a en WORK/models):  python make_pseudo.py
Pasos:
 1. Candidatas: imágenes de syntax/train y syntax/val. syntax/test se descarta entero (123 imágenes son idénticas al
    test de stenosis), y también cualquier imagen de syntax a distancia pHash <= PHASH_THR de CUALQUIER imagen de
    stenosis (train, val o test): así no entran casi duplicados de imágenes con etiqueta real ni del test.
 2. Un profesor por fold: el alumno del fold k recibe pseudoetiquetas solo del ensamble E3a del fold k (SegFormer-B3 +
    R34 entrenados sin el fold k), que nunca vio las etiquetas del fold k.
 3. Pseudoetiqueta = probabilidad media con TTA, post-proceso de E3a (umbral, área); se descartan las componentes con
    probabilidad máxima < CONF; la imagen se usa solo si queda alguna componente y los dos modelos coinciden
    (Dice entre sus máscaras >= AGREE). Imágenes sin estenosis: no se usan (no hay forma de distinguir "sin estenosis"
    de "estenosis que el profesor no ve").
Salida en results/pseudo/: pseudo_labels.npz (claves "<fold>__<split>__<nombre>", máscaras en bits empaquetados) y
pseudo_meta.json (parámetros, conteos y md5 de cada PNG de syntax usado, para verificarlo en Kaggle).
"""
import hashlib
import json
from pathlib import Path

import cv2
import imagehash
import numpy as np
import torch
from PIL import Image

from metrics import postprocess
from train import RESULTS, ROOT, WORK, make_model, predict_proba

ARCADE = ROOT / "arcade" / "arcade"
OUT = RESULTS / "pseudo"
PHASH_THR, CONF, AGREE = 10, 0.6, 0.5


def phashes(paths):
    return np.array([np.array(imagehash.phash(Image.open(p)).hash).flatten() for p in paths])


@torch.no_grad()
def probs(run, arch, x):
    m = make_model(arch, 1).cuda().to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(WORK / "models" / f"{run}.pt"))
    p = predict_proba(m, x, 512, "cuda", bs=4)[0].astype(np.float32)
    p = (p + predict_proba(m, np.ascontiguousarray(x[..., ::-1]), 512, "cuda", bs=4)[0][..., ::-1]) / 2
    del m
    torch.cuda.empty_cache()
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    thr, area = json.loads((RESULTS / "E3a_oof.json").read_text(encoding="utf-8"))["segb3+r34"]["best_cfg"]
    syn = [p for s in ("train", "val") for p in sorted((ARCADE / "syntax" / s / "images").glob("*.png"), key=lambda q: int(q.stem))]
    sten = [p for s in ("train", "val", "test") for p in (ARCADE / "stenosis" / s / "images").glob("*.png")]
    hs, ht = phashes(syn), phashes(sten)
    dmin = np.array([(h != ht).sum(1).min() for h in hs])
    cand = [p for p, d in zip(syn, dmin) if d > PHASH_THR]
    print(f"syntax train+val: {len(syn)} | casi duplicadas de stenosis (pHash <= {PHASH_THR}): {(dmin <= PHASH_THR).sum()} | candidatas: {len(cand)}")
    x = np.stack([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in cand])[:, None]
    assert x.shape[1:] == (1, 512, 512)
    keys = [f"{p.parent.parent.name}__{p.name}" for p in cand]

    out, meta = {}, {"params": {"PHASH_THR": PHASH_THR, "CONF": CONF, "AGREE": AGREE, "thr": thr, "area": area},
                     "n_syntax": len(syn), "n_near_dup_excluded": int((dmin <= PHASH_THR).sum()), "n_candidates": len(cand),
                     "per_fold": {}, "md5": {}}
    for f in range(5):
        pa, pb = probs(f"E3a_segb3_f{f}_r512_s0", "segformer_b3", x), probs(f"E3a_r34_f{f}_r512_s0", "r34", x)
        p = (pa + pb) / 2
        ma, mb, mp = postprocess(pa, thr, area), postprocess(pb, thr, area), postprocess(p, thr, area)
        kept, n_les, low_agree, low_conf = 0, 0, 0, 0
        for i, k in enumerate(keys):
            n, lab = cv2.connectedComponents(mp[i].astype(np.uint8), connectivity=8)
            good = [c for c in range(1, n) if p[i][lab == c].max() >= CONF]
            if not good:
                low_conf += n > 1
                continue
            s = ma[i].sum() + mb[i].sum()
            if 2 * (ma[i] & mb[i]).sum() / max(s, 1) < AGREE:
                low_agree += 1
                continue
            m = np.isin(lab, good)
            out[f"{f}__{k}"] = np.packbits(m)
            kept += 1
            n_les += len(good)
            meta["md5"][k] = None
        meta["per_fold"][f] = {"images": kept, "lesions": n_les, "dropped_low_conf": low_conf, "dropped_low_agreement": low_agree,
                               "dropped_no_lesion": len(keys) - kept - low_conf - low_agree}
        print(f"fold {f}: {meta['per_fold'][f]}", flush=True)
    for k in meta["md5"]:
        sp, name = k.split("__")
        meta["md5"][k] = hashlib.md5((ARCADE / "syntax" / sp / "images" / name).read_bytes()).hexdigest()
    np.savez_compressed(OUT / "pseudo_labels.npz", **out)
    (OUT / "pseudo_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    preview(x, keys, out)


def preview(x, keys, out, n=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [k for k in out if k.startswith("0__")][:: max(1, len([k for k in out if k.startswith("0__")]) // n)][:n]
    fig, ax = plt.subplots(3, 4, figsize=(14, 11))
    for a, k in zip(ax.ravel(), sel):
        i = keys.index(k[3:])
        m = np.unpackbits(out[k])[: 512 * 512].reshape(512, 512)
        rgb = np.dstack([x[i, 0]] * 3).copy()
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, (255, 120, 0), 2)
        a.imshow(rgb)
        a.set_title(k, fontsize=8)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "pseudo_ejemplos_fold0.png", dpi=60)


if __name__ == "__main__":
    main()
