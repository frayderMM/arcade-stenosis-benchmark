"""IC 95 % bootstrap (por imágenes) de las métricas de test del benchmark E2 (Tabla de arquitecturas).

No es un nuevo uso del test: reanaliza las MISMAS probabilidades de test ya registradas en el uso de E2 (caché de
ensemble_e2.py y salidas de nnU-Net/U-Mamba), con el post-proceso fijo (POST_THR, POST_MIN_AREA). No se elige ni se
ajusta nada. Antes de calcular los IC comprueba que el F1 de píxel reproduce results/E2_test.json["post"].

  python test_cis_e2.py   -> results/E2_test_ci.json
"""
import json

import numpy as np

from ensemble_e2 import NNUNET_E2, SMP_E2, run_name
from ensemble_e3 import N_BOOT, SEED, per_image_counts
from metrics import evaluate, postprocess
from train import POST_MIN_AREA, POST_THR, RESULTS, WORK, load


def test_probs_e2(n):
    if n in NNUNET_E2:
        return np.load(WORK / "models" / run_name(n) / "test_probs_uint8.npy").astype(np.float32) / 255
    return np.load(WORK / "cache" / "ens_e2" / f"{run_name(n)}_test_tta0.npy").astype(np.float32)


def boot_all(pred, y):
    """IC 95 % del F1 de píxel (micro) y del F1 medio por imagen, remuestreando imágenes (misma semilla que E3)."""
    tp, fp, fn, f1 = per_image_counts(pred, y)
    rng = np.random.default_rng(SEED)
    n, d = len(y), []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        d.append((2 * tp[idx].sum() / (2 * tp[idx].sum() + fp[idx].sum() + fn[idx].sum()), f1[idx].mean()))
    d = np.array(d)
    return {k: [round(float(np.percentile(d[:, j], 2.5)), 4), round(float(np.percentile(d[:, j], 97.5)), 4)]
            for j, k in enumerate(("px_f1", "img_f1_mean"))}


def main():
    ref = json.loads((RESULTS / "E2_test.json").read_text())
    y = load("test")[1].astype(bool)
    out = {"note": "IC 95 % percentil, bootstrap por imágenes (2000 réplicas, semilla 0); post-proceso fijo "
                   f"{POST_THR}/{POST_MIN_AREA}; reanálisis del uso de test de E2, sin nueva selección."}
    for n in SMP_E2 + NNUNET_E2:
        pred = postprocess(test_probs_e2(n), POST_THR, POST_MIN_AREA)
        m = evaluate(pred, y)
        assert abs(m["px_f1"] - ref[n]["post"]["px_f1"]) < 1e-6, (n, m["px_f1"], ref[n]["post"]["px_f1"])
        ci = boot_all(pred, y)
        out[n] = {"px_f1": round(m["px_f1"], 4), "px_f1_ci95": ci["px_f1"],
                  "img_f1_mean": round(m["img_f1_mean"], 4), "img_f1_ci95": ci["img_f1_mean"]}
        print(f"{n:22s} px {m['px_f1']:.3f} {ci['px_f1']}  img {m['img_f1_mean']:.3f} {ci['img_f1_mean']}", flush=True)
    (RESULTS / "E2_test_ci.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
