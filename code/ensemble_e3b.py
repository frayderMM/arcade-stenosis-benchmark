"""E3b (pseudoetiquetas de syntax): selección en OOF, comparación con E3a y, solo si gana, evaluación única en test.

Regla de decisión fijada ANTES de ver resultados (2026-12-03):
  - Se elige la mejor configuración de E3b (segb3, r34 o segb3+r34; umbral × área) por px_f1 + les_f1 OOF.
  - Se compara con el ensamble E3a elegido, sobre las MISMAS imágenes (folds.json actual, 1192) y etiquetas originales,
    con bootstrap pareado por imágenes.
  - Solo si E3b supera a E3a en OOF (px_f1 + les_f1) se evalúa E3b en test, una vez. Si no, E3a queda como modelo final y
    el test no se usa.

  python ensemble_e3b.py oof    -> results/E3b_oof.json
  python ensemble_e3b.py test   -> results/E3b_test.json (se niega si E3b no ganó en OOF) y registro en test_usage_log.md
"""
import datetime
import json
import sys

import numpy as np

from ensemble_e3 import GRID, boot, labels, oof_probs, per_image_counts, short, test_probs
from metrics import evaluate, lesion_size_cuts, postprocess
from train import RESULTS, load

FOLDS = RESULTS / "data_cleaning" / "folds.json"
CANDIDATES = {"segb3": ["E3b_segb3"], "r34": ["E3b_r34"], "segb3+r34": ["E3b_segb3", "E3b_r34"]}


def score(m):
    return m["px_f1"] + m["les_f1"]


def oof():
    keys = sorted(json.loads(FOLDS.read_text())["folds"])
    yo = np.stack([labels(False)[k] for k in keys])
    cuts = lesion_size_cuts(load("train")[1])
    rep = {"n_images": len(keys)}
    probs = {}
    for name, prefixes in CANDIDATES.items():
        probs[name] = np.mean([oof_probs(x, keys) for x in prefixes], 0)
        grid = {k: evaluate(postprocess(probs[name], *k), yo) for k in GRID}
        best = max(grid, key=lambda k: score(grid[k]))
        rep[name] = {"runs": prefixes, "best_cfg": best, "oof": short(evaluate(postprocess(probs[name], *best), yo, cuts))}
        print(f"E3b {name:10s} post{best}: {rep[name]['oof']}", flush=True)
    chosen = max(CANDIDATES, key=lambda e: score(rep[e]["oof"]))
    a = json.loads((RESULTS / "E3a_oof.json").read_text())
    ca = a["chosen"]
    pa = postprocess(np.mean([oof_probs(x, keys) for x in a[ca]["runs"]], 0), *a[ca]["best_cfg"])
    pb = postprocess(probs[chosen], *rep[chosen]["best_cfg"])
    ma, mb = evaluate(pa, yo, cuts), evaluate(pb, yo, cuts)
    rep["chosen"] = chosen
    rep["E3a_same_images"] = {"name": ca, "cfg": a[ca]["best_cfg"], "oof": short(ma)}
    rep["paired_oof_E3b_minus_E3a"] = boot(per_image_counts(pb, yo), per_image_counts(pa, yo))
    rep["E3b_wins_oof"] = bool(score(mb) > score(ma))
    print("E3a (mismas imágenes):", rep["E3a_same_images"])
    print("E3b elegido:", chosen, rep[chosen]["best_cfg"], "| gana en OOF:", rep["E3b_wins_oof"])
    print("bootstrap pareado OOF (E3b − E3a):", json.dumps(rep["paired_oof_E3b_minus_E3a"]))
    (RESULTS / "E3b_oof.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


def test():
    rep = json.loads((RESULTS / "E3b_oof.json").read_text(encoding="utf-8"))
    if not rep["E3b_wins_oof"]:
        sys.exit("E3b no superó a E3a en OOF: según la regla fijada, no se usa el test. E3a queda como modelo final.")
    chosen = rep["chosen"]
    thr, area = rep[chosen]["best_cfg"]
    y = load("test")[1].astype(bool)
    cuts = lesion_size_cuts(load("train")[1])
    pred = postprocess(np.mean([test_probs(x) for x in rep[chosen]["runs"]], 0), thr, area)
    a = json.loads((RESULTS / "E3a_oof.json").read_text())
    ca = a["chosen"]
    pred_a = postprocess(np.mean([test_probs(x) for x in a[ca]["runs"]], 0), *a[ca]["best_cfg"])
    out = {"chosen": chosen, "cfg": [thr, area], "test": evaluate(pred, y, cuts),
           "bootstrap": boot(per_image_counts(pred, y)), "E3a_test": short(evaluate(pred_a, y, cuts)),
           "paired_E3b_minus_E3a": boot(per_image_counts(pred, y), per_image_counts(pred_a, y)),
           "per_image_f1": per_image_counts(pred, y)[3].tolist()}
    print(json.dumps({k: v for k, v in out.items() if k != "per_image_f1"}, indent=1))
    (RESULTS / "E3b_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    with open(RESULTS / "test_usage_log.md", "a", encoding="utf-8") as log:
        log.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} — evaluación en test de E3b (pseudoetiquetas de syntax, profesor "
                  f"por fold; ensamble '{chosen}', umbral {thr}, área {area}; elegido en OOF y evaluado solo porque superó a E3a "
                  f"en OOF según la regla fijada; sin uso para decisiones de diseño)\n")


if __name__ == "__main__":
    {"oof": oof, "test": test}[sys.argv[1]]()
