"""Análisis de errores por imagen y por lesión (NO usa test).

  python error_analysis.py val     ensamble E2 elegido + modelos individuales sobre val limpia (n=192)
  python error_analysis.py train   ensamble E2 sobre train (in-sample): imágenes que el modelo no logra ajustar
                                   = candidatas a error de anotación o casos atípicos

Salida en results/error_analysis/: <split>_per_image.csv, <split>_lesions.csv, <split>_pred_components.csv,
resumen_<split>.json y figuras <split>_peores_XX.png (imagen | GT verde / predicción roja | probabilidad).
"""
import csv
import json
import sys

import cv2
import numpy as np

from ensemble_e2 import ensemble, probs
from metrics import LESION_IOU, _component_iou, lesion_size_cuts, postprocess
from train import DUPLICATES, RESULTS, load

OUT = RESULTS / "error_analysis"
ENS = ["E2_segformer_b2", "E2_effb5", "E2_mednext_b"]  # ensamble elegido en val (E2_val_ensemble.json)
THR, AREA = 0.35, 200
SINGLE = ["E2_segformer_b2", "E2_segformer_b3", "E2_r34", "E2_convnext_t", "E2_effb5", "E2_mednext_b"]


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * np.logical_and(a, b).sum() / s


def analyse(split):
    drop = {d["val"] for d in json.loads(DUPLICATES.read_text())} if split == "val" else set()
    xs = {c: load(split, drop=drop, channels=c)[0] for c in ("raw", "ch3")}
    imgs, y, ids = load(split, drop=drop)
    y = y.astype(bool)
    cuts = lesion_size_cuts(load("train")[1])
    p = ensemble(ENS, split, xs)
    pr = postprocess(p, THR, AREA)
    singles = {}
    if split == "val":
        for n in SINGLE:
            singles[n] = postprocess(probs(n, split, xs).astype(np.float32), 0.4, 300)

    rows, les_rows, comp_rows = [], [], []
    for i, name in enumerate(ids):
        g, q, pk = y[i], pr[i], p[i]
        iou, g_area = _component_iou(q, g)
        ok = iou >= LESION_IOU
        ng, gl = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
        npc, pl, pst, pcen = cv2.connectedComponentsWithStats(q.astype(np.uint8), connectivity=8)
        missed = int((~ok.any(1)).sum()) if ok.size else ng - 1
        fps = int((~ok.any(0)).sum()) if ok.size else npc - 1
        img = imgs[i].astype(np.float32)
        r = {"id": name, "dice": dice(q, g), "n_gt": int(ng - 1), "n_pred": int(npc - 1), "missed": int(missed), "fp": int(fps),
             "gt_area": int(g.sum()), "pred_area": int(q.sum()), "img_mean": float(img.mean()), "img_std": float(img.std()),
             "p_max_outside_gt": float(pk[~g].max()) if (~g).any() else 0.0}
        for n, s in singles.items():
            r[f"dice_{n[3:]}"] = dice(s[i], g)
        if singles:
            r["n_models_dice_lt_0.3"] = int(sum(dice(s[i], g) < 0.3 for s in singles.values()))
        rows.append(r)
        for k in range(1, ng):
            m = gl == k
            ys_, xs_ = np.nonzero(m)
            a = int(m.sum())
            les_rows.append({"id": name, "lesion": k, "area": a, "size": ["small", "medium", "large"][int(np.digitize(a, cuts))],
                             "detected": bool(ok[k - 1].any()) if ok.size else False,
                             "best_iou": float(iou[k - 1].max()) if iou.shape[1] else 0.0,
                             "p_max": float(pk[m].max()), "p_mean": float(pk[m].mean()),
                             "cx": float(xs_.mean()), "cy": float(ys_.mean()),
                             "contrast": float(img[m].mean() - img[cv2.dilate(m.astype(np.uint8), np.ones((15, 15))).astype(bool) & ~m].mean())})
        for k in range(1, npc):
            m = pl == k
            comp_rows.append({"id": name, "comp": k, "area": int(pst[k, cv2.CC_STAT_AREA]),
                              "matched": bool(ok[:, k - 1].any()) if ok.size else False,
                              "p_max": float(pk[m].max()), "cx": float(pcen[k, 0]), "cy": float(pcen[k, 1])})

    OUT.mkdir(parents=True, exist_ok=True)
    for fname, data in ((f"{split}_per_image.csv", rows), (f"{split}_lesions.csv", les_rows), (f"{split}_pred_components.csv", comp_rows)):
        with open(OUT / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    summary(split, rows, les_rows, comp_rows)
    figures(split, imgs, y, pr, p, rows)


def summary(split, rows, les, comps):
    d = np.array([r["dice"] for r in rows])
    order = np.argsort(d)
    les_a = np.array([l["area"] for l in les])
    det = np.array([l["detected"] for l in les])
    con = np.array([l["contrast"] for l in les])
    s = {
        "n_images": len(rows), "dice_mean": float(d.mean()), "dice_median": float(np.median(d)),
        "imgs_dice_lt_0.1": int((d < 0.1).sum()), "imgs_dice_lt_0.3": int((d < 0.3).sum()), "imgs_dice_ge_0.7": int((d >= 0.7).sum()),
        "share_of_total_loss_from_worst_20pct": float((1 - d[order[: len(d) // 5]]).sum() / (1 - d).sum()),
        "lesions": len(les), "missed": int((~det).sum()),
        "recall_by_size": {z: float(np.mean([l["detected"] for l in les if l["size"] == z])) for z in ("small", "medium", "large")},
        "missed_area_median": float(np.median(les_a[~det])) if (~det).any() else None,
        "detected_area_median": float(np.median(les_a[det])),
        "missed_contrast_median": float(np.median(con[~det])) if (~det).any() else None,
        "detected_contrast_median": float(np.median(con[det])),
        "missed_with_p_max_gt_0.2": int(sum(l["p_max"] > 0.2 for l in les if not l["detected"])),
        "fp_components": int(sum(not c["matched"] for c in comps)),
        "fp_area_median": float(np.median([c["area"] for c in comps if not c["matched"]] or [0])),
        "fp_high_conf_pmax_gt_0.8": int(sum(c["p_max"] > 0.8 for c in comps if not c["matched"])),
        "dice_by_n_gt": {int(k): float(np.mean([r["dice"] for r in rows if r["n_gt"] == k])) for k in sorted({r["n_gt"] for r in rows})},
        "n_by_n_gt": {int(k): sum(r["n_gt"] == k for r in rows) for k in sorted({r["n_gt"] for r in rows})},
        "error_type_worst_dice_lt_0.3": {
            "solo_FN (lesión perdida, sin FP)": sum(r["dice"] < 0.3 and r["missed"] > 0 and r["fp"] == 0 for r in rows),
            "solo_FP (lesión detectada pero FP)": sum(r["dice"] < 0.3 and r["missed"] == 0 and r["fp"] > 0 for r in rows),
            "FN+FP (predice en otro sitio)": sum(r["dice"] < 0.3 and r["missed"] > 0 and r["fp"] > 0 for r in rows),
            "contorno (detecta, sin FP, dice bajo)": sum(r["dice"] < 0.3 and r["missed"] == 0 and r["fp"] == 0 for r in rows),
        },
        "worst_20": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[i].items()
                      if k in ("id", "dice", "n_gt", "missed", "fp", "gt_area", "pred_area", "n_models_dice_lt_0.3")} for i in order[:20]],
    }
    if "n_models_dice_lt_0.3" in rows[0]:
        nm = np.array([r["n_models_dice_lt_0.3"] for r in rows])
        s["imgs_failed_by_all_6_models"] = int((nm == 6).sum())
        s["imgs_failed_by_ge_4_models"] = int((nm >= 4).sum())
    (OUT / f"resumen_{split}.json").write_text(json.dumps(s, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "worst_20"}, indent=1, ensure_ascii=False, default=float))
    for w in s["worst_20"]:
        print(w)


def figures(split, imgs, y, pr, p, rows, n=24, per_page=6, order=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort([r["dice"] for r in rows])[:n] if order is None else np.asarray(order)[:n]
    for page in range(0, n, per_page):
        idx = order[page:page + per_page]
        fig, ax = plt.subplots(len(idx), 3, figsize=(12, 4 * len(idx)))
        for row, i in enumerate(idx):
            img = imgs[i]
            rgb = np.dstack([img] * 3).copy()
            for m, col in ((y[i], (0, 255, 0)), (pr[i], (255, 0, 0))):
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(rgb, cs, -1, col, 2)
            r = rows[i]
            ax[row, 0].imshow(img, cmap="gray")
            ax[row, 0].set_title(f"{r['id']}  dice={r['dice']:.2f}")
            ax[row, 1].imshow(rgb)
            ax[row, 1].set_title(f"GT verde ({r['n_gt']}) / pred rojo ({r['n_pred']}): perdidas={r['missed']} FP={r['fp']}")
            ax[row, 2].imshow(p[i], cmap="magma", vmin=0, vmax=1)
            ax[row, 2].set_title("probabilidad del ensamble")
            for a in ax[row]:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(OUT / f"{split}_peores_{page // per_page + 1:02d}.png", dpi=70)
        plt.close(fig)


if __name__ == "__main__":
    analyse(sys.argv[1])
