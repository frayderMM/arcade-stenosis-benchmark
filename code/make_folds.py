"""E3: folds agrupados por secuencia sobre train+val (etiquetas limpias) y parche de máscaras para Kaggle.

Uso local (después de clean_data.py):  python code/make_folds.py
Salida en results/data_cleaning/:
  folds.json        {"folds": {"train/12.png": 0, ...}, "excluded": [...], ...}
                    - excluidas: exclude.json (duplicados y vacías de train) y las imágenes de val idénticas (md5 de
                      píxeles) a una de train, que ya aporta su máscara (val/58 = train/218);
                    - cada grupo de groups.json (fotogramas de una secuencia, pHash <= 10) va entero a un fold;
                    - reparto voraz de grupos (mayor primero) al fold con menos imágenes; empates al azar (semilla 0).
                    - si existe folds_e3a.json, se conserva su asignación (solo se quitan las nuevas exclusiones).
  clean_patch.npz   máscaras limpias (bits empaquetados) de las imágenes que cambian; apply_clean.py las aplica
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("PAPER03_WORK", Path.home() / "paper03_work"))
SRC, CLEAN = WORK / "data" / "stenosis", WORK / "data" / "stenosis_clean"
OUT = ROOT / "results" / "data_cleaning"
N_FOLDS, SEED = 5, 0


def main():
    keys, md5, orig, clean = [], {}, {}, {}
    for s in ("train", "val"):
        ids = json.loads((SRC / s / "ids.json").read_text())
        x = np.load(SRC / s / "images.npy")
        mo, mc = np.load(SRC / s / "masks.npy").astype(bool), np.load(CLEAN / s / "masks.npy").astype(bool)
        for i, n in enumerate(ids):
            k = f"{s}/{n}"
            keys.append(k)
            md5[k] = hashlib.md5(x[i].tobytes()).hexdigest()
            orig[k], clean[k] = mo[i], mc[i]

    excluded = set(json.loads((OUT / "exclude.json").read_text()))
    train_md5 = {md5[k] for k in keys if k.startswith("train/") and k not in excluded}
    excluded |= {k for k in keys if k.startswith("val/") and md5[k] in train_md5}

    prev = OUT / "folds_e3a.json"  # asignación congelada de E3a: las corridas nuevas son comparables fold a fold
    if prev.exists():
        old = json.loads(prev.read_text())["folds"]
        assert not set(old) - set(keys), "folds_e3a.json tiene imágenes desconocidas"
    groups = [[k for k in g if k not in excluded] for g in json.loads((OUT / "groups.json").read_text())]
    groups = [g for g in groups if g]
    rng = np.random.default_rng(SEED)
    order = sorted(range(len(groups)), key=lambda i: (-len(groups[i]), rng.random()))
    count, nles, folds = np.zeros(N_FOLDS, int), np.zeros(N_FOLDS, int), {}
    for i in order:
        f = int(rng.choice(np.flatnonzero(count == count.min())))
        if prev.exists():
            f = old[groups[i][0]]
        for k in groups[i]:
            folds[k] = f
            nles[f] += int(clean[k].any())
        count[f] += len(groups[i])

    patch = {k: np.packbits(clean[k]) for k in keys if (clean[k] != orig[k]).any()}
    np.savez_compressed(OUT / "clean_patch.npz", **{k.replace("/", "__"): v for k, v in patch.items()})
    info = {"n_folds": N_FOLDS, "seed": SEED, "n_images": len(folds), "fold_sizes": count.tolist(),
            "excluded": sorted(excluded), "patched": sorted(patch),
            "multi_image_groups_per_fold": [sum(len(g) > 1 and folds[g[0]] == f for g in groups) for f in range(N_FOLDS)],
            "folds": folds}
    (OUT / "folds.json").write_text(json.dumps(info, indent=0))
    print(json.dumps({k: v for k, v in info.items() if k != "folds"}, indent=1))
    # verificación: ningún grupo repartido entre folds
    assert all(len({folds[k] for k in g}) == 1 for g in groups)


if __name__ == "__main__":
    main()
