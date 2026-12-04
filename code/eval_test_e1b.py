"""Evaluación en TEST de E1b con configuraciones cerradas en val (ver ensemble_val.py):
- cada modelo individual: umbral 0.5 y post-proceso fijo de train.py (0.4, 300 px)
- ensamble final: 4 modelos (flip + flip_ch3, 2 semillas) + TTA volteo horizontal, umbral 0.3, área mínima 200 px
Cada uso del test queda registrado en results/test_usage_log.md.
Uso: python eval_test_e1b.py
"""
import datetime
import json

import numpy as np

from ensemble_val import MODELS, probs
from metrics import evaluate, lesion_size_cuts, postprocess
from train import POST_MIN_AREA, POST_THR, RESULTS, load

ENS_THR, ENS_MIN_AREA = 0.3, 200

if __name__ == "__main__":
    xs = {c: load("test", channels=c)[0] for c in ("raw", "ch3")}
    te_y = load("test")[1].astype(bool)
    cuts = lesion_size_cuts(load("train")[1])
    out, P = {}, []
    for n, c in MODELS.items():
        p = probs(n, xs[c], tta=False)
        out[n] = {"thr0.5": evaluate(p > 0.5, te_y, cuts), "post": evaluate(postprocess(p, POST_THR, POST_MIN_AREA), te_y, cuts)}
        P.append(probs(n, xs[c], tta=True))
        print(n, " | ".join(f"{k}: px={m['px_f1']:.4f} img={m['img_f1_mean']:.4f} les={m['les_f1']:.4f} fp={m['fp_per_img']:.2f}"
                            for k, m in out[n].items()), flush=True)
    ens = evaluate(postprocess(np.mean(P, 0), ENS_THR, ENS_MIN_AREA), te_y, cuts)
    out["ensemble_4_tta_post"] = ens
    print("ENSAMBLE", json.dumps({k: round(v, 4) for k, v in ens.items()}))
    (RESULTS / "E1b_test.json").write_text(json.dumps(out, indent=1))
    with open(RESULTS / "test_usage_log.md", "a", encoding="utf-8") as log:
        log.write(f"- {datetime.datetime.now():%Y-%m-%d %H:%M} — evaluación en test de E1b (4 modelos individuales + "
                  f"ensamble 4×TTA, umbral {ENS_THR}, área {ENS_MIN_AREA}; configuraciones cerradas en val; "
                  f"sin uso para decisiones de diseño)\n")
