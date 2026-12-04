"""Fase 0: convierte las anotaciones COCO de ARCADE/stenosis en máscaras binarias 512x512
y detecta imágenes de val duplicadas (exactas o casi exactas) respecto de train.

Salida: data/stenosis/{split}/{images.npy, masks.npy, ids.json} y results/val_duplicates.json
Con --masks-only solo genera las máscaras (uso en Kaggle, donde val_duplicates.json ya viene calculado).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("PAPER03_ARCADE", ROOT / "arcade" / "arcade")) / "stenosis"
WORK = Path(os.environ.get("PAPER03_WORK", Path.home() / "paper03_work"))
OUT = Path(os.environ.get("PAPER03_DATA", WORK / "data" / "stenosis"))
STENOSIS_CAT = 26
PHASH_MAX_DIST = 6


def build_split(split):
    coco = json.loads((SRC / split / "annotations" / f"{split}.json").read_text())
    images = sorted(coco["images"], key=lambda im: im["id"])
    anns = {}
    for a in coco["annotations"]:
        if a["category_id"] == STENOSIS_CAT:
            anns.setdefault(a["image_id"], []).append(a)

    imgs = np.zeros((len(images), 512, 512), np.uint8)
    masks = np.zeros((len(images), 512, 512), np.uint8)
    names = []
    for k, im in enumerate(images):
        path = SRC / split / "images" / im["file_name"]
        imgs[k] = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        for a in anns.get(im["id"], []):
            for poly in a["segmentation"]:
                pts = np.round(np.array(poly, np.float32).reshape(-1, 2)).astype(np.int32)
                cv2.fillPoly(masks[k], [pts], 1)
        names.append(im["file_name"])

    (OUT / split).mkdir(parents=True, exist_ok=True)
    np.save(OUT / split / "images.npy", imgs)
    np.save(OUT / split / "masks.npy", masks)
    (OUT / split / "ids.json").write_text(json.dumps(names))
    fg = masks.mean()
    print(f"{split}: {len(images)} imágenes, fracción de píxeles de lesión {fg:.4%}, "
          f"imágenes sin lesión {(masks.reshape(len(images), -1).max(1) == 0).sum()}")
    return names


def hashes(split, names):
    import imagehash
    from PIL import Image
    md5, ph = [], []
    for n in names:
        p = SRC / split / "images" / n
        md5.append(hashlib.md5(p.read_bytes()).hexdigest())
        ph.append(np.array(imagehash.phash(Image.open(p)).hash).flatten())
    return md5, np.array(ph)


if __name__ == "__main__":
    names = {s: build_split(s) for s in ["train", "val", "test"]}
    if "--masks-only" in sys.argv:
        sys.exit(0)
    tr_md5, tr_ph = hashes("train", names["train"])
    va_md5, va_ph = hashes("val", names["val"])
    dups = []
    for i, n in enumerate(names["val"]):
        dist = (tr_ph != va_ph[i]).sum(1)
        if va_md5[i] in tr_md5 or dist.min() <= PHASH_MAX_DIST:
            dups.append({"val": n, "train": names["train"][int(dist.argmin())], "phash_dist": int(dist.min())})
    (ROOT / "results" / "val_duplicates.json").write_text(json.dumps(dups, indent=1))
    print(f"val duplicadas respecto de train: {len(dups)} -> excluidas de la evaluación en val limpia")
