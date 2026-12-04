"""Métricas de segmentación de estenosis.

Píxel:
  - *global* (micro): TP/FP/FN acumulados sobre todos los píxeles del split.
  - *por imagen* (macro): F1 calculado por imagen y promediado (estilo challenge ARCADE;
    si GT y predicción están vacías la imagen cuenta F1=1).
Lesión (componentes conexas, conectividad 8):
  - una lesión GT se considera detectada si alguna componente predicha tiene IoU >= LESION_IOU con ella;
  - una componente predicha es FP si no alcanza ese IoU con ninguna lesión GT.
  - recall estratificado por terciles de área de la lesión GT (cortes fijos calculados en train).
"""
import cv2
import numpy as np

LESION_IOU = 0.1


def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def components(mask):
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return [lab == i for i in range(1, n)]


def _component_iou(pr, gt):
    """IoU entre cada lesión GT y cada componente predicha, vía tabla de contingencia de etiquetas
    (equivale a comparar máscara a máscara, pero en O(píxeles) aunque haya miles de componentes)."""
    ng, gl = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    npr, pl = cv2.connectedComponents(pr.astype(np.uint8), connectivity=8)
    cont = np.bincount((gl.astype(np.int64) * npr + pl).ravel(), minlength=ng * npr).reshape(ng, npr)
    g_area, p_area = cont.sum(1)[1:], cont.sum(0)[1:]
    inter = cont[1:, 1:]
    iou = inter / np.maximum(g_area[:, None] + p_area[None, :] - inter, 1)
    return np.where(inter > 0, iou, 0.0), g_area


def evaluate(preds, gts, size_cuts=None):
    """preds, gts: arrays binarios (N, H, W)."""
    preds, gts = preds.astype(bool), gts.astype(bool)
    tp = np.logical_and(preds, gts).sum()
    fp = np.logical_and(preds, ~gts).sum()
    fn = np.logical_and(~preds, gts).sum()
    p, r, f = _f1(tp, fp, fn)
    res = {"px_precision": p, "px_recall": r, "px_f1": f, "px_iou": tp / (tp + fp + fn)}

    img_f1, l_tp, l_fp, l_fn, sizes, hits = [], 0, 0, 0, [], []
    for pr, gt in zip(preds, gts):
        t = np.logical_and(pr, gt).sum()
        if pr.sum() == 0 and gt.sum() == 0:
            img_f1.append(1.0)
        else:
            img_f1.append(2 * t / (pr.sum() + gt.sum()))
        iou, g_area = _component_iou(pr, gt)  # (lesiones GT, componentes predichas)
        ok = iou >= LESION_IOU
        sizes.extend(g_area)
        hits.extend(ok.any(1))
        l_fp += int((~ok.any(0)).sum())
    hits, sizes = np.array(hits), np.array(sizes)
    l_tp, l_fn = int(hits.sum()), int((~hits).sum())
    lp, lr, lf = _f1(l_tp, l_fp, l_fn)
    res.update({"img_f1_mean": float(np.mean(img_f1)), "les_precision": lp, "les_recall": lr,
                "les_f1": lf, "fp_per_img": l_fp / len(preds)})
    if size_cuts is not None:
        bins = np.digitize(sizes, size_cuts)
        for b, name in enumerate(["small", "medium", "large"]):
            sel = bins == b
            res[f"les_recall_{name}"] = float(hits[sel].mean()) if sel.any() else float("nan")
    return {k: float(v) for k, v in res.items()}


def postprocess(p, thr, min_area):
    """Binariza probabilidades (N,H,W) con umbral thr y elimina componentes de área < min_area."""
    out = np.zeros(p.shape, bool)
    for k in range(len(p)):
        n, lab, st, _ = cv2.connectedComponentsWithStats((p[k] > thr).astype(np.uint8), connectivity=8)
        keep = np.where(st[1:, cv2.CC_STAT_AREA] >= min_area)[0] + 1
        out[k] = np.isin(lab, keep)
    return out


def lesion_size_cuts(gts):
    sizes = [c.sum() for g in gts for c in components(g)]
    return np.percentile(sizes, [100 / 3, 200 / 3])
