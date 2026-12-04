"""Integridad de datos entre entornos.

  python verify_data.py make   -> (local) escribe results/arcade_manifest.json con el md5 de cada archivo de
                                  ARCADE/stenosis y el md5 de las máscaras/imágenes generadas por prepare_data.py
  python verify_data.py check  -> (Kaggle) recalcula todo y termina con error ante cualquier diferencia
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("PAPER03_ARCADE", ROOT / "arcade" / "arcade")) / "stenosis"
WORK = Path(os.environ.get("PAPER03_WORK", Path.home() / "paper03_work"))
DATA = Path(os.environ.get("PAPER03_DATA", WORK / "data" / "stenosis"))
MANIFEST = Path(os.environ.get("PAPER03_MANIFEST", ROOT / "results" / "arcade_manifest.json"))


def compute():
    files = {p.relative_to(SRC).as_posix(): hashlib.md5(p.read_bytes()).hexdigest()
             for p in sorted(SRC.rglob("*")) if p.is_file()}
    arrays = {f"{s}/{n}": hashlib.md5(np.ascontiguousarray(np.load(DATA / s / f"{n}.npy")).tobytes()).hexdigest()
              for s in ["train", "val", "test"] for n in ["images", "masks"]}
    return {"files": files, "arrays": arrays}


if __name__ == "__main__":
    cur = compute()
    if sys.argv[1] == "make":
        MANIFEST.write_text(json.dumps(cur, indent=0))
        print(f"manifiesto: {len(cur['files'])} archivos, {len(cur['arrays'])} arrays -> {MANIFEST}")
    else:
        ref = json.loads(MANIFEST.read_text())
        bad = [k for k in ref["files"] if cur["files"].get(k) != ref["files"][k]]
        extra = sorted(set(cur["files"]) - set(ref["files"]))
        bad_arr = [k for k in ref["arrays"] if cur["arrays"].get(k) != ref["arrays"][k]]
        print(f"archivos distintos/faltantes: {len(bad)} | archivos extra: {len(extra)} | arrays distintos: {bad_arr}")
        if bad or bad_arr:
            print("ejemplos:", bad[:10])
            sys.exit("ERROR: los datos de Kaggle no coinciden con la copia local; se detiene el entrenamiento")
        print("OK: datos idénticos a la copia local")
