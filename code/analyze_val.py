"""Diagnóstico en VAL (nunca test) de los modelos E1:
  1) características de componentes FP vs TP (área, probabilidad máxima)
  2) barrido de umbral de probabilidad y área mínima de componente (post-proceso)
  3) ensamble de semillas (promedio de probabilidades)
Uso: python analyze_val.py
"""
import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from metrics import LESION_IOU, evaluate, lesion_size_cuts, postprocess
from train import DUPLICATES, RESULTS, WORK, UNet, load, normalize


@torch.no_grad()
def probs(model, imgs, res, dev="cuda", bs=8):
    model.eval()
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(imgs[i:i + bs]).to(dev).float().unsqueeze(1) / 255
        xr = F.interpolate(x, size=res, mode="area") if res != 512 else x
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(normalize(xr)).float()
        if res != 512:
            lg = F.interpolate(lg, size=512, mode="bilinear", align_corners=False)
        out.append(torch.sigmoid(lg).squeeze(1).cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def component_stats(p, gt, thr=0.5):
    rows = []
    for k in range(len(p)):
        n, lab = cv2.connectedComponents((p[k] > thr).astype(np.uint8), connectivity=8)
        for c in range(1, n):
            m = lab == c
            inter = (m & gt[k]).sum()
            ng, glab = cv2.connectedComponents(gt[k].astype(np.uint8), connectivity=8)
            iou = max([(m & (glab == g)).sum() / (m | (glab == g)).sum() for g in range(1, ng)] or [0])
            rows.append((m.sum(), float(p[k][m].max()), iou >= LESION_IOU, inter > 0))
    return np.array(rows, dtype=float)


if __name__ == "__main__":
    dup = {d["val"] for d in json.loads(DUPLICATES.read_text())}
    va_x, va_y, _ = load("val", drop=dup)
    va_y = va_y.astype(bool)
    cuts = lesion_size_cuts(load("train")[1])
    report = {}
    for res in [256, 512]:
        P = []
        for s in [0, 1, 2]:
            m = UNet(32).cuda().to(memory_format=torch.channels_last)
            m.load_state_dict(torch.load(WORK / "models" / f"E1_unet_r{res}_s{s}.pt"))
            P.append(probs(m, va_x, res))
        P = np.stack(P).astype(np.float32)

        st = component_stats(P[0], va_y)
        tp, fp = st[st[:, 2] == 1], st[st[:, 2] == 0]
        print(f"\n=== {res}px semilla 0: {len(tp)} componentes TP, {len(fp)} FP")
        for name, a in [("TP", tp), ("FP", fp)]:
            print(f"  {name}: área p10/p50/p90 = {np.percentile(a[:, 0], [10, 50, 90]).round()}, "
                  f"prob.máx p10/p50/p90 = {np.percentile(a[:, 1], [10, 50, 90]).round(2)}")
        print(f"  FP que tocan alguna lesión real (IoU<{LESION_IOU}): {fp[:, 3].mean():.0%}")

        grid = {}
        for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            for ma in [0, 50, 100, 200, 300]:
                ms = [evaluate(postprocess(P[s], thr, ma), va_y) for s in range(3)]
                grid[(thr, ma)] = {k: float(np.mean([m[k] for m in ms])) for k in ["px_f1", "img_f1_mean", "les_f1", "fp_per_img", "les_recall"]}
        base = grid[(0.5, 0)]
        best_px = max(grid, key=lambda k: grid[k]["px_f1"])
        best_les = max(grid, key=lambda k: grid[k]["les_f1"])
        print(f"  base thr=0.5 sin filtro: {base}")
        print(f"  mejor F1 píxel  {best_px}: {grid[best_px]}")
        print(f"  mejor F1 lesión {best_les}: {grid[best_les]}")
        ens = evaluate(postprocess(P.mean(0), *best_les), va_y, cuts)
        ens05 = evaluate(P.mean(0) > 0.5, va_y, cuts)
        print(f"  ensamble 3 semillas thr=0.5: px_f1={ens05['px_f1']:.4f} les_f1={ens05['les_f1']:.4f} fp/img={ens05['fp_per_img']:.2f}")
        print(f"  ensamble + post {best_les}: px_f1={ens['px_f1']:.4f} les_f1={ens['les_f1']:.4f} fp/img={ens['fp_per_img']:.2f}")
        report[res] = {"grid": {f"{k[0]}_{k[1]}": v for k, v in grid.items()}, "ens05": ens05, "ens_post": ens}
    (RESULTS / "E1_val_postproc.json").write_text(json.dumps(report, indent=1))
