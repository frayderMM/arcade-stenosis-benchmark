"""Evaluación en TEST de configuraciones cerradas (baselines). Registro de protocolo:
- Solo se evalúan modelos cuya configuración ya está fijada; ninguna decisión de diseño posterior usa estas cifras.
- Cada uso del test queda registrado en results/test_usage_log.md.

Uso: python eval_test.py --tag E1_unet
"""
import argparse
import datetime
import json
from collections import defaultdict

import numpy as np
import torch

from metrics import evaluate, lesion_size_cuts
from train import RESULTS, WORK, UNet, load, predict

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="E1_unet")
a = ap.parse_args()

dev = "cuda"
te_x, te_y, _ = load("test")
cuts = lesion_size_cuts(load("train")[1])
rows, groups = [], defaultdict(list)
for f in sorted(RESULTS.glob(f"runs/{a.tag}_r*_s*/results.json")):
    cfg = json.loads(f.read_text())["config"]
    model = UNet(cfg["base"]).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(WORK / "models" / f"{f.parent.name}.pt", map_location=dev))
    m = evaluate(predict(model, te_x, cfg["res"], dev)[0], te_y, cuts)
    rows.append({"run": f.parent.name, **m})
    groups[cfg["res"]].append(m)
    print(f.parent.name, f"px_f1={m['px_f1']:.4f} img_f1={m['img_f1_mean']:.4f} les_f1={m['les_f1']:.4f}", flush=True)

cols = ["px_f1", "px_precision", "px_recall", "px_iou", "img_f1_mean", "les_f1", "les_precision", "les_recall",
        "les_recall_small", "les_recall_medium", "les_recall_large", "fp_per_img"]
summary = {res: {c: (float(np.mean([m[c] for m in ms])), float(np.std([m[c] for m in ms], ddof=1)))
                 for c in cols} | {"n_seeds": len(ms)} for res, ms in sorted(groups.items())}
(RESULTS / f"{a.tag}_test.json").write_text(json.dumps({"runs": rows, "summary": summary}, indent=1))
with open(RESULTS / "test_usage_log.md", "a", encoding="utf-8") as log:
    log.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} — evaluación en test de {a.tag} "
              f"({len(rows)} modelos, configuraciones cerradas; sin uso para decisiones de diseño)\n")
for res, s in summary.items():
    print(res, {c: f"{v[0]:.4f}±{v[1]:.4f}" for c, v in s.items() if c != "n_seeds"})
