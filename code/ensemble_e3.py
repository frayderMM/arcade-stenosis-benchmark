"""E3a: selección fuera de fold (OOF) y evaluación única en test, con IC por bootstrap.

  python ensemble_e3.py oof    une las predicciones OOF de los 5 folds, compara candidatos y barre umbral × área;
                               elige (ensamble, umbral, área) por px_f1 + les_f1 OOF. Etiquetas de referencia = ORIGINALES
                               (las mismas con que se evalúa el test); también informa con las limpias.
                               Salida: results/E3a_oof.json
  python ensemble_e3.py test   aplica lo elegido (promedio de los 5 modelos de fold de cada arquitectura) al test, una
                               vez; IC 95 % por bootstrap de imágenes y comparación pareada con el ensamble E2.
                               Salida: results/E3a_test.json y registro en results/test_usage_log.md
Probabilidades en WORK/preds (uint8, TTA de volteo horizontal), generadas por train.py --folds.
"""
import datetime
import json
import sys

import numpy as np

from metrics import evaluate, lesion_size_cuts, postprocess
from train import RESULTS, WORK, load

PREDS = WORK / "preds"
FOLDS = RESULTS / "data_cleaning" / "folds_e3a.json"  # folds con que se entrenó E3a (congelados)
CANDIDATES = {"segb3": ["E3a_segb3"], "r34": ["E3a_r34"], "segb3+r34": ["E3a_segb3", "E3a_r34"]}
CONTROL = {"r34_orig (control, etiquetas originales)": ["E3a_r34_orig"]}
GRID = [(t, a) for t in (0.3, 0.35, 0.4, 0.45, 0.5) for a in (0, 100, 200, 300, 400)]
KEYS = ["px_f1", "img_f1_mean", "les_f1", "les_recall", "fp_per_img", "les_recall_small"]
N_BOOT, SEED = 2000, 0


def run(prefix, f):
    return f"{prefix}_f{f}_r512_s0"


def labels(clean):
    out = {}
    for s in ("train", "val"):
        _, y, ids = load(s, clean=clean)
        out.update({f"{s}/{n}": m.astype(bool) for n, m in zip(ids, y)})
    return out


def oof_probs(prefix, keys):
    """Probabilidades OOF de los 5 folds, ordenadas como keys."""
    p = {}
    for f in range(5):
        ids = json.loads((PREDS / f"{run(prefix, f)}_oof_ids.json").read_text())
        arr = np.load(PREDS / f"{run(prefix, f)}_oof.npy")
        p.update(zip(ids, arr))
    return np.stack([p[k] for k in keys]).astype(np.float32) / 255


def test_probs(prefix):
    return np.mean([np.load(PREDS / f"{run(prefix, f)}_test.npy").astype(np.float32) / 255 for f in range(5)], 0)


def short(m):
    return {k: round(m[k], 4) for k in KEYS if k in m}


def oof():
    keys = sorted(json.loads(FOLDS.read_text())["folds"])
    y_orig, y_clean = labels(False), labels(True)
    yo, yc = np.stack([y_orig[k] for k in keys]), np.stack([y_clean[k] for k in keys])
    cuts = lesion_size_cuts(load("train")[1])
    rep = {}
    for name, prefixes in (CANDIDATES | CONTROL).items():
        p = np.mean([oof_probs(x, keys) for x in prefixes], 0)
        grid = {k: evaluate(postprocess(p, *k), yo) for k in GRID}
        best = max(grid, key=lambda k: grid[k]["px_f1"] + grid[k]["les_f1"])
        rep[name] = {"runs": prefixes, "best_cfg": best,
                     "oof_orig_labels": short(evaluate(postprocess(p, *best), yo, cuts)),
                     "oof_clean_labels": short(evaluate(postprocess(p, *best), yc, cuts)),
                     "oof_fixed_post_0.4_300": short(grid[(0.4, 300)])}
        print(f"{name:42s} post{best}: {rep[name]['oof_orig_labels']}", flush=True)
    chosen = max(CANDIDATES, key=lambda e: rep[e]["oof_orig_labels"]["px_f1"] + rep[e]["oof_orig_labels"]["les_f1"])
    rep["chosen"] = chosen
    rep["effect_of_cleaning_r34 (OOF, etiquetas originales, post fijo 0.4/300)"] = {
        "clean": rep["r34"]["oof_fixed_post_0.4_300"], "orig": rep[list(CONTROL)[0]]["oof_fixed_post_0.4_300"]}
    print("ELEGIDO:", chosen, rep[chosen]["best_cfg"])
    (RESULTS / "E3a_oof.json").write_text(json.dumps(rep, indent=1))


def per_image_counts(pred, y):
    """TP, FP, FN de píxel y F1 por imagen, para el bootstrap."""
    tp = (pred & y).sum((1, 2)).astype(float)
    fp = (pred & ~y).sum((1, 2)).astype(float)
    fn = (~pred & y).sum((1, 2)).astype(float)
    s = pred.sum((1, 2)) + y.sum((1, 2))
    f1 = np.where(s == 0, 1.0, 2 * tp / np.maximum(s, 1))
    return tp, fp, fn, f1


def boot(a_counts, b_counts=None):
    """IC 95 % del F1 de píxel (micro) y del F1 medio por imagen; con b, IC de la diferencia a − b (pareado)."""
    rng = np.random.default_rng(SEED)
    n = len(a_counts[0])
    def stats(c, idx):
        tp, fp, fn, f1 = (x[idx] for x in c)
        return 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()), f1.mean()
    draws = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        sa = stats(a_counts, idx)
        draws.append(sa if b_counts is None else tuple(x - y for x, y in zip(sa, stats(b_counts, idx))))
    d = np.array(draws)
    out = {}
    for j, name in enumerate(("px_f1", "img_f1_mean")):
        out[name] = {"ci95": [float(np.percentile(d[:, j], 2.5)), float(np.percentile(d[:, j], 97.5))]}
        if b_counts is not None:
            out[name]["p_le_0"] = float((d[:, j] <= 0).mean())
    return out


def test():
    rep = json.loads((RESULTS / "E3a_oof.json").read_text())
    chosen = rep["chosen"]
    thr, area = rep[chosen]["best_cfg"]
    y = load("test")[1].astype(bool)
    cuts = lesion_size_cuts(load("train")[1])
    p = np.mean([test_probs(x) for x in rep[chosen]["runs"]], 0)
    pred = postprocess(p, thr, area)
    m = evaluate(pred, y, cuts)
    out = {"chosen": chosen, "cfg": [thr, area], "test": m, "bootstrap": boot(per_image_counts(pred, y))}
    # E2 (ensamble elegido en val, probabilidades con TTA en caché) para la comparación pareada
    e2 = json.loads((RESULTS / "E2_val_ensemble.json").read_text())
    c2 = e2["chosen"]
    p2 = np.mean([np.load(WORK / "cache" / "ens_e2" / f"{n}_r512_s0_test_tta1.npy").astype(np.float32) for n in e2[c2]["models"]], 0)
    pred2 = postprocess(p2, *e2[c2]["best_cfg"])
    out["E2_ensemble"] = {"name": c2, "test": short(evaluate(pred2, y, cuts))}
    out["paired_E3a_minus_E2"] = boot(per_image_counts(pred, y), per_image_counts(pred2, y))
    out["per_image_f1"] = per_image_counts(pred, y)[3].tolist()
    print(json.dumps({k: v for k, v in out.items() if k != "per_image_f1"}, indent=1))
    (RESULTS / "E3a_test.json").write_text(json.dumps(out, indent=1))
    with open(RESULTS / "test_usage_log.md", "a", encoding="utf-8") as log:
        log.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} — evaluación en test de E3a (CV agrupado 5 folds sobre train+val "
                  f"limpio; ensamble '{chosen}' de los 5 modelos de fold, TTA, umbral {thr}, área {area}; todo cerrado en OOF; "
                  f"sin uso para decisiones de diseño)\n")


if __name__ == "__main__":
    {"oof": oof, "test": test}[sys.argv[1]]()
