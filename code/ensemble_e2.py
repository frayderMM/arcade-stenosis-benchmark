"""E2: ensambles de arquitecturas, elegidos en VAL y evaluados una sola vez en TEST.

  python ensemble_e2.py val   promedio de probabilidades (TTA volteo horizontal) de los ensambles candidatos y
                              barrido umbral × área mínima; el mejor (px_f1 + les_f1) queda en results/E2_val_ensemble.json
  python ensemble_e2.py test  evalúa en test cada modelo E2 (umbral 0.5 y post-proceso fijo de train.py), los nnU-Net
                              y U-Mamba (probabilidades guardadas por nnunet_run.py) y el ensamble elegido en val, sin cambiar
                              nada; registra el uso en results/test_usage_log.md
"""
import datetime
import json
import sys

import numpy as np
import torch

from channels import N_CHANNELS
from metrics import evaluate, lesion_size_cuts, postprocess
from train import DUPLICATES, POST_MIN_AREA, POST_THR, RESULTS, WORK, load, make_model, predict_proba

SMP_E2 = ["E2_segformer_b2", "E2_effb5", "E2_r34", "E2_effb4", "E2_convnext_t", "E2_mednext_b", "E2_segformer_b3",
          "E2_csnet", "E2_swinunetr", "E2_dscnet", "E2_frunet"]
NNUNET_E2 = ["E2_nnunet", "E2_nnunet_resencm", "E2_umamba_bot", "E2_umamba_enc"]  # U-Mamba se añadió el 2026-11-02
E1B = ["E1b_r34_pw3_flip_r512_s0", "E1b_r34_pw3_flip_r512_s1", "E1b_r34_pw3_flip_ch3_r512_s0", "E1b_r34_pw3_flip_ch3_r512_s1"]
ENSEMBLES = {
    "segb2+effb5": ["E2_segformer_b2", "E2_effb5"],
    "segb2+effb5+r34": ["E2_segformer_b2", "E2_effb5", "E2_r34"],
    "segb2+effb5+mednext": ["E2_segformer_b2", "E2_effb5", "E2_mednext_b"],
    "top5 E2": ["E2_segformer_b2", "E2_effb5", "E2_r34", "E2_effb4", "E2_mednext_b"],
    "segb2+effb5+E1b(4)": ["E2_segformer_b2", "E2_effb5", *E1B],
}
KEYS = ["px_f1", "img_f1_mean", "les_f1", "les_recall", "fp_per_img"]
GRID = [(t, a) for t in (0.3, 0.35, 0.4, 0.45, 0.5) for a in (0, 100, 200, 300, 400)]


def run_name(n):
    return n if n.endswith(("_s0", "_s1")) else f"{n}_r512_s0"


def config(n):
    return json.loads((RESULTS / "runs" / run_name(n) / "results.json").read_text())["config"]


def probs(n, split, xs, tta=True):
    """Probabilidades a 512 (float16), en caché en WORK/cache/ens_e2 para no repetir inferencias."""
    f = WORK / "cache" / "ens_e2" / f"{run_name(n)}_{split}_tta{int(tta)}.npy"
    if f.exists():
        return np.load(f)
    c = config(n)
    m = make_model(c["arch"], N_CHANNELS[c["channels"]]).cuda().to(memory_format=torch.channels_last)
    m.load_state_dict(torch.load(WORK / "models" / f"{run_name(n)}.pt"))
    x = xs[c["channels"]]
    p = predict_proba(m, x, 512, "cuda", bs=4)[0].astype(np.float32)
    if tta:
        p = (p + predict_proba(m, np.ascontiguousarray(x[..., ::-1]), 512, "cuda", bs=4)[0][..., ::-1]) / 2
    del m
    torch.cuda.empty_cache()
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, p.astype(np.float16))
    return p.astype(np.float16)


def ensemble(names, split, xs):
    return np.mean([probs(n, split, xs).astype(np.float32) for n in names], 0)


def val():
    dup = {d["val"] for d in json.loads(DUPLICATES.read_text())}
    xs = {c: load("val", drop=dup, channels=c)[0] for c in ("raw", "ch3")}
    y = load("val", drop=dup)[1].astype(bool)
    cuts = lesion_size_cuts(load("train")[1])
    report = {}
    for ens, names in ENSEMBLES.items():
        p = ensemble(names, "val", xs)
        grid = {k: evaluate(postprocess(p, *k), y) for k in GRID}
        best = max(grid, key=lambda k: grid[k]["px_f1"] + grid[k]["les_f1"])
        b = evaluate(postprocess(p, *best), y, cuts)
        report[ens] = {"models": names, "best_cfg": best, "best": b, "fixed_post": {k: grid[(POST_THR, POST_MIN_AREA)][k] for k in KEYS}}
        print(f"{ens:22s} post{best}: px={b['px_f1']:.4f} img={b['img_f1_mean']:.4f} les={b['les_f1']:.4f} "
              f"rec={b['les_recall']:.3f} fp={b['fp_per_img']:.2f}", flush=True)
    chosen = max(report, key=lambda e: report[e]["best"]["px_f1"] + report[e]["best"]["les_f1"])
    report["chosen"] = chosen
    print("ELEGIDO para test:", chosen, report[chosen]["best_cfg"])
    (RESULTS / "E2_val_ensemble.json").write_text(json.dumps(report, indent=1))


def test():
    rep = json.loads((RESULTS / "E2_val_ensemble.json").read_text())
    chosen = rep["chosen"]
    thr, area = rep[chosen]["best_cfg"]
    xs = {c: load("test", channels=c)[0] for c in ("raw", "ch3")}
    te_ids, y = load("test")[2], load("test")[1].astype(bool)
    cuts = lesion_size_cuts(load("train")[1])
    out = {}

    def show(n, p):
        out[n] = {"thr0.5": evaluate(p > 0.5, y, cuts), "post": evaluate(postprocess(p, POST_THR, POST_MIN_AREA), y, cuts)}
        print(f"{n:22s}", " | ".join(f"{k}: px={m['px_f1']:.4f} img={m['img_f1_mean']:.4f} les={m['les_f1']:.4f} "
                                     f"rec={m['les_recall']:.3f} fp={m['fp_per_img']:.2f}" for k, m in out[n].items()), flush=True)

    for n in SMP_E2:
        show(n, probs(n, "test", xs, tta=False).astype(np.float32))
    for n in NNUNET_E2:  # mismo orden de casos que load("test"), con TTA por espejo de nnU-Net
        show(n, np.load(WORK / "models" / run_name(n) / "test_probs_uint8.npy").astype(np.float32) / 255)
    assert len(te_ids) == len(y)
    ens = evaluate(postprocess(ensemble(rep[chosen]["models"], "test", xs), thr, area), y, cuts)
    out[f"ensemble {chosen}"] = {"cfg": [thr, area], "post": ens}
    print("ENSAMBLE", chosen, (thr, area), json.dumps({k: round(v, 4) for k, v in ens.items()}))
    (RESULTS / "E2_test.json").write_text(json.dumps(out, indent=1))
    with open(RESULTS / "test_usage_log.md", "a", encoding="utf-8") as log:
        log.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} — evaluación en test de E2 ({len(SMP_E2)} arquitecturas "
                  f"+ {len(NNUNET_E2)} nnU-Net/U-Mamba individuales, umbral 0.5 y post fijo; ensamble '{chosen}' con TTA, umbral {thr}, área "
                  f"{area}; todo cerrado en val; sin uso para decisiones de diseño)\n")


if __name__ == "__main__":
    {"val": val, "test": test}[sys.argv[1]]()
