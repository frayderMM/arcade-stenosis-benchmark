"""Análisis de errores del ensamble E3a sobre sus predicciones fuera de fold (train+val, n=1194; NO usa test).

  python error_analysis_e3.py

Además del análisis por imagen y por lesión:
  - descomposición de los píxeles FP: (a) componentes espurias (sin lesión asociada) frente a (b) sobreextensión de
    componentes que sí detectan una lesión; y de los FN: (c) lesiones perdidas frente a (d) infrasegmentación;
  - por cada detección correcta: razón de área y de longitud (eje mayor de minAreaRect) predicción / referencia;
  - persistencia: cuáles de las peores imágenes de val en E2 siguen fallando.
Salida en results/error_analysis/e3a_*: CSV, resumen JSON y figuras de las peores imágenes.
"""
import csv
import json

import cv2
import numpy as np

from ensemble_e3 import FOLDS, labels, oof_probs
from error_analysis import dice, figures
from metrics import LESION_IOU, _component_iou, lesion_size_cuts, postprocess
from train import RESULTS, load

OUT = RESULTS / "error_analysis"


def length(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cv2.minAreaRect(max(cs, key=cv2.contourArea))[1]) if cs else 0.0


def main():
    oof = json.loads((RESULTS / "E3a_oof.json").read_text())
    chosen = oof["chosen"]
    thr, area = oof[chosen]["best_cfg"]
    fmap = json.loads(FOLDS.read_text())["folds"]
    keys = sorted(fmap)
    y_all = labels(False)
    y = np.stack([y_all[k] for k in keys])
    p = np.mean([oof_probs(x, keys) for x in oof[chosen]["runs"]], 0)
    pr = postprocess(p, thr, area)
    imgs_all = {}
    for s in ("train", "val"):
        x, _, ids = load(s)
        imgs_all.update({f"{s}/{n}": im for n, im in zip(ids, x)})
    imgs = np.stack([imgs_all[k] for k in keys])
    cuts = lesion_size_cuts(load("train")[1])

    rows, les_rows, det_rows = [], [], []
    px = dict(fp_spurious=0, fp_overext=0, fn_missed=0, fn_under=0, tp=0)
    for i, k in enumerate(keys):
        g, q, pk = y[i], pr[i], p[i]
        iou, g_area = _component_iou(q, g)
        ok = iou >= LESION_IOU
        ng, gl = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)
        npc, pl = cv2.connectedComponents(q.astype(np.uint8), connectivity=8)
        matched_pred = ok.any(0) if ok.size else np.zeros(npc - 1, bool)
        detected = ok.any(1) if ok.size else np.zeros(ng - 1, bool)
        spur = np.isin(pl, np.flatnonzero(~matched_pred) + 1)
        missed = np.isin(gl, np.flatnonzero(~detected) + 1)
        fp, fn = q & ~g, g & ~q
        px["fp_spurious"] += int((fp & spur).sum())
        px["fp_overext"] += int((fp & ~spur).sum())
        px["fn_missed"] += int((fn & missed).sum())
        px["fn_under"] += int((fn & ~missed).sum())
        px["tp"] += int((q & g).sum())
        for c in np.flatnonzero(matched_pred) + 1:  # detecciones correctas: forma frente a sus lesiones
            mc = pl == c
            gt_c = np.isin(gl, np.flatnonzero(ok[:, c - 1]) + 1)
            det_rows.append({"id": k, "area_ratio": mc.sum() / gt_c.sum(), "len_ratio": length(mc) / max(length(gt_c), 1),
                             "gt_area": int(gt_c.sum()), "pred_area": int(mc.sum()), "dice": dice(mc, gt_c)})
        for c in range(1, ng):
            m = gl == c
            les_rows.append({"id": k, "area": int(m.sum()), "size": ["small", "medium", "large"][int(np.digitize(m.sum(), cuts))],
                             "detected": bool(detected[c - 1]), "p_max": float(pk[m].max())})
        rows.append({"id": k, "fold": fmap[k], "dice": dice(q, g), "n_gt": ng - 1, "n_pred": npc - 1,
                     "missed": int((~detected).sum()), "fp": int((~matched_pred).sum()), "gt_area": int(g.sum()),
                     "pred_area": int(q.sum()), "fp_px_spurious": int((fp & spur).sum()), "fp_px_overext": int((fp & ~spur).sum())})

    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("e3a_per_image.csv", rows), ("e3a_lesions.csv", les_rows), ("e3a_detections.csv", det_rows)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    d = np.array([r["dice"] for r in rows])
    fp_tot, fn_tot = px["fp_spurious"] + px["fp_overext"], px["fn_missed"] + px["fn_under"]
    ar = np.array([r["area_ratio"] for r in det_rows])
    lr = np.array([r["len_ratio"] for r in det_rows])
    det = np.array([l["detected"] for l in les_rows])
    worst = sorted(rows, key=lambda r: r["dice"])
    e2_bad = ["val/" + w["id"] for w in json.loads((OUT / "resumen_val.json").read_text(encoding="utf-8"))["worst_20"][:15]]
    by_id = {r["id"]: r for r in rows}
    s = {
        "chosen": chosen, "cfg": [thr, area], "n_images": len(rows),
        "dice_mean": float(d.mean()), "dice_median": float(np.median(d)),
        "imgs_dice_lt_0.1": int((d < 0.1).sum()), "imgs_dice_lt_0.3": int((d < 0.3).sum()), "imgs_dice_ge_0.7": int((d >= 0.7).sum()),
        "pixels": px | {"precision": px["tp"] / (px["tp"] + fp_tot), "recall": px["tp"] / (px["tp"] + fn_tot)},
        "fp_share_spurious_components": px["fp_spurious"] / fp_tot, "fp_share_overextension": px["fp_overext"] / fp_tot,
        "fn_share_missed_lesions": px["fn_missed"] / fn_tot, "fn_share_undersegmentation": px["fn_under"] / fn_tot,
        "precision_if_no_spurious": px["tp"] / (px["tp"] + px["fp_overext"]),
        "precision_if_no_overextension": px["tp"] / (px["tp"] + px["fp_spurious"]),
        "detections": {"n": len(det_rows), "area_ratio_median": float(np.median(ar)), "len_ratio_median": float(np.median(lr)),
                       "share_area_ratio_gt_2": float((ar > 2).mean()), "share_len_ratio_gt_1.5": float((lr > 1.5).mean()),
                       "share_area_ratio_lt_0.5": float((ar < 0.5).mean())},
        "lesions": len(les_rows), "missed": int((~det).sum()),
        "recall_by_size": {z: float(np.mean([l["detected"] for l in les_rows if l["size"] == z])) for z in ("small", "medium", "large")},
        "missed_with_p_max_gt_0.2": int(sum(l["p_max"] > 0.2 for l in les_rows if not l["detected"])),
        "error_type_dice_lt_0.3": {
            "FN+FP (otra estenosis del árbol)": sum(r["dice"] < 0.3 and r["missed"] > 0 and r["fp"] > 0 for r in rows),
            "solo FP": sum(r["dice"] < 0.3 and r["missed"] == 0 and r["fp"] > 0 for r in rows),
            "solo FN": sum(r["dice"] < 0.3 and r["missed"] > 0 and r["fp"] == 0 for r in rows),
            "detecta sin FP pero dice bajo (forma)": sum(r["dice"] < 0.3 and r["missed"] == 0 and r["fp"] == 0 for r in rows)},
        "dice_by_split": {sp: float(np.mean([r["dice"] for r in rows if r["id"].startswith(sp)])) for sp in ("train", "val")},
        "dice_by_fold": {f: float(np.mean([r["dice"] for r in rows if r["fold"] == f])) for f in range(5)},
        "e2_worst_val_now": {k: round(by_id[k]["dice"], 3) for k in e2_bad if k in by_id},
        "worst_30": [{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in r.items()} for r in worst[:30]],
    }
    (OUT / "resumen_e3a_oof.json").write_text(json.dumps(s, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "worst_30"}, indent=1, ensure_ascii=False, default=float))
    for w in s["worst_30"]:
        print(w)
    figures("e3a_oof", imgs, y, pr, p, rows, n=36)


if __name__ == "__main__":
    main()
