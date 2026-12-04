"""¿Por qué fallan las imágenes difíciles: imagen difícil o etiqueta dudosa? (predicciones OOF de E3a; NO usa test)

  python failure_characteristics.py

Compara imágenes que fallan (Dice < 0.3 en OOF) con las bien predichas (Dice >= 0.7) en tres grupos de variables:
  imagen   : brillo, contraste, rango dinámico, ruido, nitidez, borde negro, visibilidad y cantidad de vaso (Frangi)
  etiqueta : n.º de lesiones, área mínima y total, elongación, fracción del polígono sobre vaso, contraste local de
             la lesión, pertenencia a un par de fotogramas con etiquetas inconsistentes (clean_data.py)
  modelo   : probabilidad máxima fuera de la referencia, acuerdo entre SegFormer-B3 y R34
Para cada variable: medianas, AUC (capacidad de separar fallo de acierto) y prueba de Mann-Whitney con corrección de Holm.
Luego un clasificador (regresión logística, CV de 5 folds) con cada grupo de variables, y una clasificación heurística
de cada imagen que falla: "probable problema de etiqueta" / "probable imagen difícil" / "ambos" / "sin explicar".
Salida en results/error_analysis/caract_*.{csv,json,png}
"""
import csv
import json

import cv2
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ensemble_e3 import FOLDS, labels, oof_probs
from metrics import postprocess
from train import RESULTS, load

OUT = RESULTS / "error_analysis"
IMG_F = ["img_mean", "img_std", "dyn_range", "noise_sigma", "sharpness", "border_frac", "vessel_frac", "vessel_contrast"]
LAB_F = ["n_lesions", "min_lesion_area", "total_lesion_area", "max_elongation", "min_on_vessel", "min_lesion_contrast",
         "inconsistent_pair"]
MOD_F = ["p_max_outside_gt", "model_agreement"]


def noise_sigma(img):
    """Estimador de ruido de Immerkær (1996): filtro paso-alto 3×3 que anula bordes lineales."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(img.astype(np.float32), -1, k))[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * r.mean() / 6)


def image_feats(img, fr):
    valid = img > 8
    v = img[valid].astype(np.float32)
    vessel = fr > 64
    bg = valid & ~cv2.dilate(vessel.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return {"img_mean": float(v.mean()), "img_std": float(v.std()),
            "dyn_range": float(np.percentile(v, 99) - np.percentile(v, 1)),
            "noise_sigma": noise_sigma(img),
            "sharpness": float(cv2.Laplacian(cv2.GaussianBlur(img, (3, 3), 0), cv2.CV_32F)[valid].var()),
            "border_frac": float(1 - valid.mean()), "vessel_frac": float(vessel[valid].mean()),
            "vessel_contrast": float(np.median(img[bg]) - np.median(img[vessel])) if vessel.any() and bg.any() else 0.0}


def label_feats(img, fr, g):
    n, lab, st, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=8)
    if n == 1:
        return {"n_lesions": 0, "min_lesion_area": 0, "total_lesion_area": 0, "max_elongation": 0,
                "min_on_vessel": 1.0, "min_lesion_contrast": 0.0}
    el, onv, con = [], [], []
    near_vessel = cv2.dilate((fr > 32).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    for c in range(1, n):
        m = lab == c
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        w, h = cv2.minAreaRect(max(cs, key=cv2.contourArea))[1]
        el.append(max(w, h) / max(min(w, h), 1))
        onv.append(near_vessel[m].mean())
        ring = cv2.dilate(m.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool) & ~m
        con.append(float(img[ring].mean() - img[m].mean()))  # > 0: la lesión es más oscura (contraste) que su entorno
    return {"n_lesions": n - 1, "min_lesion_area": int(st[1:, cv2.CC_STAT_AREA].min()), "total_lesion_area": int(g.sum()),
            "max_elongation": float(max(el)), "min_on_vessel": float(min(onv)), "min_lesion_contrast": float(min(con))}


def main():
    oof = json.loads((RESULTS / "E3a_oof.json").read_text())
    ch = oof["chosen"]
    thr, area = oof[ch]["best_cfg"]
    keys = sorted(json.loads(FOLDS.read_text())["folds"])
    dice = {r["id"]: float(r["dice"]) for r in csv.DictReader(open(OUT / "e3a_per_image.csv", encoding="utf-8"))}
    ya = labels(False)
    y = np.stack([ya[k] for k in keys])
    ps = {x: oof_probs(x, keys) for x in oof[ch]["runs"]}
    p = np.mean(list(ps.values()), 0)
    bins = {x: postprocess(q, thr, area) for x, q in ps.items()}
    rep = json.loads((RESULTS / "data_cleaning" / "report.json").read_text(encoding="utf-8"))
    incons = {k for pr in rep["pair_log"] if pr["kind"] == "inconsistent" for k in (pr["a"], pr["b"])}
    img_d, fr_d = {}, {}
    for s in ("train", "val"):
        x, _, ids = load(s)
        f3 = load(s, channels="ch3")[0][:, 2]  # canal Frangi (caché de channels.py)
        img_d.update({f"{s}/{n}": im for n, im in zip(ids, x)})
        fr_d.update({f"{s}/{n}": f for n, f in zip(ids, f3)})

    rows = []
    a, b = list(bins.values())[:2]
    for i, k in enumerate(keys):
        img, fr, g = img_d[k], fr_d[k], y[i]
        r = {"id": k, "dice": dice[k]}
        r.update(image_feats(img, fr))
        r.update(label_feats(img, fr, g))
        r["inconsistent_pair"] = int(k in incons)
        outside = ~cv2.dilate(g.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        r["p_max_outside_gt"] = float(p[i][outside].max())
        s_ = a[i].sum() + b[i].sum()
        r["model_agreement"] = 1.0 if s_ == 0 else float(2 * (a[i] & b[i]).sum() / s_)
        rows.append(r)

    with open(OUT / "caract_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    d = np.array([r["dice"] for r in rows])
    fail, good = d < 0.3, d >= 0.7
    stats = []
    for grp, feats in (("imagen", IMG_F), ("etiqueta", LAB_F), ("modelo", MOD_F)):
        for f in feats:
            v = np.array([r[f] for r in rows], float)
            auc = roc_auc_score(np.r_[np.ones(fail.sum()), np.zeros(good.sum())], np.r_[v[fail], v[good]])
            pval = mannwhitneyu(v[fail], v[good]).pvalue
            stats.append({"grupo": grp, "variable": f, "mediana_fallan": float(np.median(v[fail])),
                          "mediana_aciertan": float(np.median(v[good])), "AUC": float(auc), "p": float(pval)})
    order = np.argsort([s["p"] for s in stats])  # Holm
    m = len(stats)
    for rank, j in enumerate(order):
        stats[j]["p_holm"] = float(min(1.0, stats[j]["p"] * (m - rank)))
    for j in range(1, m):  # monotonía de Holm
        stats[order[j]]["p_holm"] = max(stats[order[j]]["p_holm"], stats[order[j - 1]]["p_holm"])

    sel = fail | good
    yy = fail[sel].astype(int)
    model_auc = {}
    for name, feats in (("solo imagen", IMG_F), ("solo etiqueta", LAB_F), ("solo modelo", MOD_F),
                        ("imagen + etiqueta", IMG_F + LAB_F), ("todas", IMG_F + LAB_F + MOD_F)):
        X = np.array([[r[f] for f in feats] for r in rows], float)[sel]
        pr_ = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
                                X, yy, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        model_auc[name] = float(roc_auc_score(yy, pr_))

    # clasificación heurística de las imágenes que fallan (umbrales = percentiles de TODAS las imágenes)
    pct = {f: np.percentile([r[f] for r in rows], q) for f, q in
           (("vessel_contrast", 10), ("dyn_range", 10), ("vessel_frac", 10), ("sharpness", 10), ("noise_sigma", 90))}
    def hard_image(r):
        why = [f for f in ("vessel_contrast", "dyn_range", "vessel_frac", "sharpness") if r[f] <= pct[f]]
        why += ["noise_sigma"] if r["noise_sigma"] >= pct["noise_sigma"] else []
        return why
    def label_issue(r):
        why = []
        if r["p_max_outside_gt"] > 0.8 and r["model_agreement"] >= 0.5:
            why.append("ambos modelos coinciden con alta confianza fuera de la etiqueta")
        if r["n_lesions"] and r["min_on_vessel"] < 0.6:
            why.append("polígono en buena parte fuera del vaso")
        if r["n_lesions"] and r["min_lesion_contrast"] < 0:
            why.append("la zona etiquetada no es más oscura que su entorno (sin estrechamiento visible)")
        if r["inconsistent_pair"]:
            why.append("fotograma con etiquetas inconsistentes respecto de otro de la secuencia")
        if r["n_lesions"] == 0:
            why.append("máscara vacía")
        return why
    cls = []
    for r in rows:
        if r["dice"] >= 0.3:
            continue
        hi, li = hard_image(r), label_issue(r)
        c = "ambos" if hi and li else "probable imagen difícil" if hi else "probable problema de etiqueta" if li else "sin explicar"
        cls.append({"id": r["id"], "dice": round(r["dice"], 3), "clase": c, "imagen": hi, "etiqueta": li})
    # misma heurística en las que aciertan, como referencia de cuán frecuente es cada señal
    base = {"imagen difícil": float(np.mean([bool(hard_image(r)) for r in rows if r["dice"] >= 0.7])),
            "señal de etiqueta": float(np.mean([bool(label_issue(r)) for r in rows if r["dice"] >= 0.7]))}
    counts = {c: sum(x["clase"] == c for x in cls) for c in ("probable problema de etiqueta", "probable imagen difícil", "ambos", "sin explicar")}
    sig = {}
    for x in cls:
        for s_ in x["etiqueta"] + x["imagen"]:
            sig[s_] = sig.get(s_, 0) + 1
    out = {"n_fallan": int(fail.sum()), "n_aciertan": int(good.sum()), "variables": stats, "auc_por_grupo": model_auc,
           "clasificacion_fallos": counts, "señales_en_fallos": sig, "frecuencia_en_aciertos": base,
           "umbrales_imagen_dificil": {k: float(v) for k, v in pct.items()}, "fallos": cls}
    (OUT / "caract_resumen.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"fallan {fail.sum()} | aciertan {good.sum()}")
    for s_ in sorted(stats, key=lambda s: s["p"]):
        print(f"{s_['grupo']:9s} {s_['variable']:22s} fallan={s_['mediana_fallan']:9.3f} aciertan={s_['mediana_aciertan']:9.3f} "
              f"AUC={s_['AUC']:.2f} p_holm={s_['p_holm']:.2g}")
    print("AUC (CV) para predecir el fallo:", json.dumps(model_auc, ensure_ascii=False))
    print("clasificación:", counts, "| señales:", sig, "| frecuencia de señales en aciertos:", base)
    figure(cls, img_d, ya, keys, p, thr, area)


def figure(cls, img_d, ya, keys, p, thr, area, per_class=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = []
    for c in ("probable problema de etiqueta", "probable imagen difícil", "ambos", "sin explicar"):
        pick += [x for x in cls if x["clase"] == c][:per_class]
    fig, ax = plt.subplots(len(pick), 2, figsize=(9, 4.2 * len(pick)), squeeze=False)
    for r, x in enumerate(pick):
        k = x["id"]
        i = keys.index(k)
        img = img_d[k]
        rgb = np.dstack([img] * 3).copy()
        q = postprocess(p[i:i + 1], thr, area)[0]
        for m, col in ((ya[k], (0, 255, 0)), (q, (255, 0, 0))):
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, col, 2)
        ax[r, 0].imshow(img, cmap="gray")
        ax[r, 0].set_title(f"{k} dice={x['dice']:.2f}", fontsize=9)
        ax[r, 1].imshow(rgb)
        why = "; ".join(x["etiqueta"] + x["imagen"]) or "-"
        ax[r, 1].set_title(f"{x['clase']}\n{why[:90]}", fontsize=8)
        for a_ in ax[r]:
            a_.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "caract_ejemplos.png", dpi=60)
    plt.close(fig)


if __name__ == "__main__":
    main()
