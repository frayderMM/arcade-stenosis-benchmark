"""Tablas consolidadas de todos los experimentos (val y test), generadas desde los JSON de results/.
Las cifras de docs/ salen de aquí; no transcribir a mano.
Uso: python make_tables.py   -> results/tablas_resultados.md
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(os.environ.get("PAPER03_RESULTS", Path(__file__).resolve().parents[1] / "results"))
COLS = [("px_f1", "F1 píxel"), ("px_iou", "IoU"), ("img_f1_mean", "F1 medio/img"), ("les_f1", "F1 lesión"),
        ("les_recall", "Recall lesión"), ("les_recall_small", "Recall peq."), ("fp_per_img", "FP/img")]
NAMES = {"r34": "U-Net ResNet34", "convnext_t": "U-Net ConvNeXt-T", "effb4": "U-Net EfficientNet-B4",
         "effb5": "U-Net EfficientNet-B5", "segformer_b2": "SegFormer MiT-B2", "segformer_b3": "SegFormer MiT-B3",
         "swinunetr": "Swin-UNETR", "mednext_b": "MedNeXt-B", "dscnet": "DSCNet", "frunet": "FR-UNet",
         "csnet": "CS²-Net", "nnunet": "nnU-Net v2 (planes por defecto)", "nnunet_resencm": "nnU-Net v2 ResEnc-M",
         "umamba_bot": "U-Mamba Bot", "umamba_enc": "U-Mamba Enc"}


def fmt(v, key=""):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.2f}" if key == "fp_per_img" else f"{v:.3f}"


def table(rows, first="Modelo", extra=()):
    head = [first, *[c for _, c in COLS], *[e for e, _ in extra]]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, m, ex in rows:
        out.append("| " + " | ".join([name.replace("|", "·"), *[fmt(m.get(k), k) for k, _ in COLS], *[str(x) for x in ex]]) + " |")
    return "\n".join(out)


def runs(prefix):
    for d in sorted((RESULTS / "runs").glob(f"{prefix}*")):
        if (d / "results.json").exists():
            yield d.name, json.loads((d / "results.json").read_text())


def val_metrics(r, post):
    return r["val_post"] if post else (r.get("val_at512") or r["val"])


def mean_sd(group):
    keys = group[0].keys()
    return {k: float(np.mean([g[k] for g in group])) for k in keys if isinstance(group[0][k], (int, float))}, \
           {k: float(np.std([g[k] for g in group])) for k in keys if isinstance(group[0][k], (int, float))}


def e1():
    groups = defaultdict(list)
    for name, r in runs("E1_unet"):
        groups[f"U-Net desde cero {r['config']['res']} px"].append(val_metrics(r, False))
    rows = []
    for g, ms in groups.items():
        m, sd = mean_sd(ms)
        rows.append((f"{g} (n={len(ms)})", m, [f"±{sd['px_f1']:.3f}"]))
    t = json.loads((RESULTS / "E1_unet_test.json").read_text())["summary"]
    test_rows = [(f"U-Net desde cero {res} px (n={v['n_seeds']})", {k: x[0] for k, x in v.items() if isinstance(x, list)},
                  [f"±{v['px_f1'][1]:.3f}"]) for res, v in t.items()]
    return ("## E1 — U-Net desde cero, efecto de la resolución (50 épocas, WCE+Dice, pos_weight 10)\n\n"
            "### Val limpia (n=192), media de semillas, umbral 0.5\n\n" + table(rows, extra=[("DE F1 píxel", 0)]) +
            "\n\n### Test (n=300), media de semillas, umbral 0.5\n\n" + table(test_rows, extra=[("DE F1 píxel", 0)]))


def e1b():
    groups = defaultdict(list)
    for name, r in runs("E1b_"):
        groups[name.rsplit("_r512", 1)[0]].append(r["val_post"])
    rows = []
    for g, ms in groups.items():
        m, sd = mean_sd(ms)
        rows.append((f"{g} (n={len(ms)})", m, [f"±{sd['px_f1']:.3f}"]))
    t = json.loads((RESULTS / "E1b_test.json").read_text())
    test_rows = [(n, v["post"], []) for n, v in t.items() if "post" in v]
    test_rows.append(("Ensamble 4 modelos + TTA (umbral 0.3, área 200)", t["ensemble_4_tta_post"], []))
    ens = json.loads((RESULTS / "E1b_val_ensemble.json").read_text())
    ens_rows = [(k, v["best"], [tuple(v["best_cfg"])]) for k, v in ens.items()]
    return ("## E1b — U-Net ResNet34 preentrenada + EMA, 512 px, 100 épocas (cadena de mejoras)\n\n"
            "### Val limpia, con post-proceso fijo (umbral 0.4, área 300), media de 2 semillas\n\n" +
            table(rows, "Configuración", [("DE F1 píxel", 0)]) +
            "\n\n### Ensambles en val (selección de umbral × área)\n\n" + table(ens_rows, "Ensamble", [("Umbral, área", 0)]) +
            "\n\n### Test (n=300), modelos con post-proceso fijo y ensamble elegido en val\n\n" + table(test_rows))


def e2():
    rows = []
    for name, r in runs("E2_"):
        key = name.removeprefix("E2_").removesuffix("_r512_s0")
        c = r["config"]
        rows.append((NAMES.get(key, key), r["val_post"], [c["epochs"], round(r.get("train_min", 0)),
                                                         f"{r['n_params'] / 1e6:.1f}M" if r.get("n_params") else "—"]))
    rows.sort(key=lambda x: -x[1]["px_f1"])
    t = json.loads((RESULTS / "E2_test.json").read_text())
    vals = {NAMES.get(n.removeprefix("E2_"), n): r for n, r in t.items() if n.startswith("E2_")}
    val_by_name = {n: m for n, m, _ in rows}
    test_rows = [(n, v["post"], [fmt(val_by_name[n]["px_f1"]) if n in val_by_name else "—"]) for n, v in vals.items()]
    test_rows.sort(key=lambda x: -x[1]["px_f1"])
    ens = [(k, v["post"], [tuple(v["cfg"])]) for k, v in t.items() if k.startswith("ensemble")]
    ev = json.loads((RESULTS / "E2_val_ensemble.json").read_text())
    ens_val = [(k, v["best"], [tuple(v["best_cfg"])]) for k, v in ev.items() if k != "chosen"]
    return ("## E2 — Comparación de arquitecturas con presupuesto igual (60 000 muestras, 1 semilla)\n\n"
            "Pipeline propio: 60 épocas, pos_weight 3, volteo horizontal, EMA, lr 5e-4. nnU-Net/U-Mamba: 20 épocas de "
            "nnU-Net (250 iteraciones × batch 12). Post-proceso fijo (umbral 0.4, área 300) para todos.\n\n"
            "### Val limpia (n=192)\n\n" + table(rows, extra=[("Épocas", 0), ("Min. entren. (T4)", 0), ("Parámetros", 0)]) +
            "\n\n### Ensambles en val (con TTA; selección de umbral × área)\n\n" +
            table(ens_val, "Ensamble", [("Umbral, área", 0)]) + f"\n\nElegido para test: **{ev['chosen']}**" +
            "\n\n### Test (n=300)\n\n" + table(test_rows, extra=[("F1 píxel en val", 0)]) +
            "\n\n### Ensamble final en test\n\n" + table(ens, "Ensamble", [("Umbral, área", 0)]))


if __name__ == "__main__":
    parts = ["# Tablas de resultados (generadas por code/make_tables.py)\n",
             "Métricas: F1 píxel = micro sobre todos los píxeles del split; F1 medio/img = macro por imagen; "
             "lesión = componentes conexas (conectividad 8) con IoU ≥ 0.1; FP/img = componentes predichas sin lesión "
             "asociada por imagen. Recall peq. = tercil inferior de área de lesión (cortes calculados en train).\n",
             e1(), e1b(), e2()]
    (RESULTS / "tablas_resultados.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print("escrito", RESULTS / "tablas_resultados.md")
