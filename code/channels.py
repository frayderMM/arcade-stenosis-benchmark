"""Canales de entrada adicionales (E1b), calculados sobre la imagen original y guardados en caché.

  raw  : imagen original (1 canal)
  ch3  : imagen original + CLAHE + realce de vasos (Frangi, crestas oscuras)

Los canales se calculan antes del aumento de datos; el aumento espacial se aplica igual a todos,
el de intensidad solo a los canales de imagen (ver train.augment).
Uso: python channels.py ch3   (precalcula la caché de train/val/test)
"""
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from skimage.filters import frangi

N_INTENSITY = {"raw": 1, "ch3": 2}  # canales a los que se aplica aumento de intensidad
N_CHANNELS = {"raw": 1, "ch3": 3}


def _ch3(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    # Escalas acordes al calibre de los vasos (~5–20 px) y suavizado previo: con sigma=1 el filtro
    # responde sobre todo al ruido de fondo (comparación visual en results/figs/E1b_frangi_params.png).
    smooth = cv2.GaussianBlur(img, (0, 0), 1.5)
    f = frangi(smooth.astype(np.float32) / 255, sigmas=(3, 4, 6, 8, 10), black_ridges=True)
    f = np.clip(f / (np.percentile(f, 99.5) + 1e-8), 0, 1)
    return np.stack([img, clahe, (f * 255).astype(np.uint8)])


def build(imgs, channels, cache=None):
    """imgs: (N,H,W) uint8 -> (N,C,H,W) uint8."""
    if channels == "raw":
        return imgs[:, None]
    if cache is not None and cache.exists():
        out = np.load(cache)
        if out.shape[0] == len(imgs):
            return out
    with Pool() as pool:
        out = np.stack(pool.map(_ch3, list(imgs), chunksize=16))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, out)
    return out


if __name__ == "__main__":
    from train import WORK, load
    for split in ["train", "val", "test"]:
        x = build(load(split)[0], sys.argv[1], WORK / "cache" / f"{split}_{sys.argv[1]}.npy")
        print(split, x.shape, flush=True)
