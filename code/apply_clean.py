"""Construye PAPER03_CLEAN_DATA (train/val con etiquetas limpias) a partir de PAPER03_DATA y clean_patch.npz.
Uso (Kaggle, tras prepare_data.py):  python apply_clean.py <ruta a clean_patch.npz>
Las imágenes y el orden no cambian; solo se sustituyen las máscaras de las imágenes del parche."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("PAPER03_WORK", Path.home() / "paper03_work"))
SRC = Path(os.environ.get("PAPER03_DATA", WORK / "data" / "stenosis"))
DST = Path(os.environ.get("PAPER03_CLEAN_DATA", WORK / "data" / "stenosis_clean"))

patch = np.load(sys.argv[1])
done = 0
for s in ("train", "val"):
    (DST / s).mkdir(parents=True, exist_ok=True)
    ids = json.loads((SRC / s / "ids.json").read_text())
    masks = np.load(SRC / s / "masks.npy")
    for key in patch.files:
        sp, name = key.split("__")
        if sp == s:
            masks[ids.index(name)] = np.unpackbits(patch[key])[: 512 * 512].reshape(512, 512).astype(masks.dtype)
            done += 1
    np.save(DST / s / "masks.npy", masks)
    for f in ("images.npy", "ids.json"):
        shutil.copy(SRC / s / f, DST / s / f)
assert done == len(patch.files), (done, len(patch.files))
print(f"apply_clean: {done} máscaras sustituidas -> {DST}")
