"""Reúne results/runs/*/results.json en results/resumen.md (con media ± DE si hay varias semillas).
Incluye la evaluación con post-proceso (val_post) cuando la corrida la tiene."""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(os.environ.get("PAPER03_RESULTS", Path(__file__).resolve().parents[1] / "results"))
COLS = [("px_f1", "F1 píxel"), ("px_precision", "Prec. píxel"), ("px_recall", "Recall píxel"), ("px_iou", "IoU"),
        ("img_f1_mean", "F1 medio/img"), ("les_f1", "F1 lesión"), ("les_precision", "Prec. lesión"),
        ("les_recall", "Recall lesión"), ("les_recall_small", "Recall peq."), ("les_recall_medium", "Recall med."),
        ("les_recall_large", "Recall gde."), ("fp_per_img", "FP/img")]


def fmt(v, c):
    return f"{v:.2f}" if c == "fp_per_img" else f"{v:.4f}"


rows = sorted((json.loads(f.read_text()) | {"name": f.parent.name} for f in RESULTS.glob("runs/*/results.json")),
              key=lambda r: (r["config"]["tag"], r["config"]["res"], r["config"]["seed"]))

lines = ["## Corridas individuales (val limpia, evaluación a 512 y nativa)", "",
         "| Corrida | GPU | Eval. | " + " | ".join(c[1] for c in COLS) + " | Min. entren. |",
         "|---|---|---|" + "---|" * len(COLS) + "---|"]
for r in rows:
    for key, label in [("val_at512", "512"), ("val_native", "nativa"), ("val_post", "512+post")]:
        if key not in r or (key == "val_native" and r["config"]["res"] == 512):
            continue
        m = r[key]
        vals = " | ".join(fmt(m.get(c, float("nan")), c) for c, _ in COLS)
        lines.append(f"| {r['name']} | {r.get('gpu', 'RTX 4050 local')} | {label} | {vals} | {r['train_min']:.0f} |")

groups = defaultdict(list)
for r in rows:
    for key, label in [("val_at512", ""), ("val_post", " +post")]:
        if key in r:
            groups[(r["config"]["tag"], r["config"]["res"], r["config"]["epochs"], label)].append(r[key])
lines += ["", "## Media ± DE entre semillas (val limpia, evaluación a 512)", "",
          "| Configuración | n semillas | " + " | ".join(c[1] for c in COLS) + " |",
          "|---|---|" + "---|" * len(COLS)]
for (tag, res, ep, label), ms in groups.items():
    cells = []
    for c, _ in COLS:
        v = np.array([m.get(c, np.nan) for m in ms], float)
        cells.append(fmt(np.nanmean(v), c) + (f" ± {fmt(np.nanstd(v, ddof=1), c)}" if len(v) > 1 else ""))
    lines.append(f"| {tag} {res}px {ep}ep{label} | {len(ms)} | " + " | ".join(cells) + " |")

out = RESULTS / "resumen.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
