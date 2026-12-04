"""Ensamble de modelos E1b en VAL (nunca test): promedio de probabilidades, TTA con volteo horizontal
y barrido de umbral × área mínima de componente para fijar la configuración que pasará a test.
Uso: python ensemble_val.py
"""
import json

import numpy as np
import torch

from channels import N_CHANNELS
from metrics import evaluate, lesion_size_cuts, postprocess
from train import DUPLICATES, RESULTS, WORK, load, make_model, predict_proba

MODELS = {  # nombre -> canales
    "E1b_r34_pw3_flip_r512_s0": "raw", "E1b_r34_pw3_flip_r512_s1": "raw",
    "E1b_r34_pw3_flip_ch3_r512_s0": "ch3", "E1b_r34_pw3_flip_ch3_r512_s1": "ch3",
}
ENSEMBLES = {
    "flip (2)": ["E1b_r34_pw3_flip_r512_s0", "E1b_r34_pw3_flip_r512_s1"],
    "flip_ch3 (2)": ["E1b_r34_pw3_flip_ch3_r512_s0", "E1b_r34_pw3_flip_ch3_r512_s1"],
    "flip + flip_ch3 (4)": list(MODELS),
}
KEYS = ["px_f1", "img_f1_mean", "les_f1", "les_recall", "fp_per_img"]


def probs(name, x, tta):
    m = make_model("r34", N_CHANNELS[MODELS[name]]).cuda().to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(WORK / "models" / f"{name}.pt"))
    p = predict_proba(m, x, 512, "cuda")[0].astype(np.float32)
    if tta:
        p = (p + predict_proba(m, np.ascontiguousarray(x[..., ::-1]), 512, "cuda")[0][..., ::-1].astype(np.float32)) / 2
    return p


if __name__ == "__main__":
    dup = {d["val"] for d in json.loads(DUPLICATES.read_text())}
    xs = {c: load("val", drop=dup, channels=c)[0] for c in ("raw", "ch3")}
    va_y = load("val", drop=dup)[1].astype(bool)
    cuts = lesion_size_cuts(load("train")[1])
    report = {}
    for tta in (False, True):
        P = {n: probs(n, xs[c], tta) for n, c in MODELS.items()}
        for ens, names in ENSEMBLES.items():
            p = np.mean([P[n] for n in names], 0)
            grid = {(t, a): evaluate(postprocess(p, t, a), va_y) for t in (0.3, 0.4, 0.5, 0.6) for a in (0, 100, 200, 300, 400)}
            base, best = grid[(0.5, 0)], max(grid, key=lambda k: grid[k]["px_f1"] + grid[k]["les_f1"])
            key = f"{ens} | TTA={'sí' if tta else 'no'}"
            report[key] = {"thr0.5": {k: base[k] for k in KEYS}, "best_cfg": best,
                           "best": {k: v for k, v in evaluate(postprocess(p, *best), va_y, cuts).items()}}
            b = report[key]["best"]
            print(f"{key:32s} thr0.5: px={base['px_f1']:.4f} les={base['les_f1']:.4f} fp={base['fp_per_img']:.2f} | "
                  f"post{best}: px={b['px_f1']:.4f} img={b['img_f1_mean']:.4f} les={b['les_f1']:.4f} "
                  f"rec={b['les_recall']:.3f} fp={b['fp_per_img']:.2f}", flush=True)
    (RESULTS / "E1b_val_ensemble.json").write_text(json.dumps(report, indent=1, default=str))
