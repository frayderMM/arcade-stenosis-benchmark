"""nnU-Net v2 (y su fork U-Mamba) con nuestros datos, split y métricas.

  python nnunet_run.py setup --planners default,resencm
      1) Dataset501_ARCADE en nnUNet_raw a partir de DATA/{train,val,test} (los mismos npy que usa train.py);
         imagesTr = train + val limpia (sin los duplicados de val_duplicates.json); val y test también aparte.
      2) plan & preprocess 2d por planner; 3) splits_final.json con un único fold: train -> val limpia;
      4) clases de trainer con número de épocas tomado de PAPER03_NNUNET_EPOCHS.
  python nnunet_run.py train --tag E2_nnunet --planner default --trainer nnUNetTrainerP03 --epochs 100
      entrena el fold 0, predice val y test (probabilidades) y escribe RESULTS/runs/{tag}_r512_s0/results.json
      con las métricas de val (umbral 0.5 y post-proceso fijo de train.py). En test solo se guardan
      probabilidades (uint8) para evaluarlas cuando la configuración esté cerrada; aquí no se calculan métricas.
Requiere nnUNet_raw, nnUNet_preprocessed y nnUNet_results en el entorno.
"""
import argparse
import inspect
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from metrics import evaluate, lesion_size_cuts, postprocess
from train import DUPLICATES, POST_MIN_AREA, POST_THR, RESULTS, WORK, load

DS_ID, DS = 501, "Dataset501_ARCADE"
PLANNERS = {"default": ("ExperimentPlanner", "nnUNetPlans"), "resencm": ("nnUNetPlannerResEncM", "nnUNetResEncUNetMPlans")}
RAW = Path(os.environ.get("nnUNet_raw", ".")) / DS
PRE = Path(os.environ.get("nnUNet_preprocessed", ".")) / DS
TRAINER_TEMPLATE = '''import os
import torch
from {module} import {base}


class {name}({base}):
    """{base} con número de épocas tomado de PAPER03_NNUNET_EPOCHS (generado por nnunet_run.py)."""
    def __init__(self, {sig}):
        super().__init__({call})
        self.num_epochs = int(os.environ["PAPER03_NNUNET_EPOCHS"])
        if "PAPER03_NNUNET_ITERS" in os.environ:  # solo para pruebas rápidas del pipeline
            self.num_iterations_per_epoch = self.num_val_iterations_per_epoch = int(os.environ["PAPER03_NNUNET_ITERS"])
'''


def sh(*cmd, env=None):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, env=env)


def split_ids():
    dup = {d["val"] for d in json.loads(DUPLICATES.read_text())}
    return {"train": load("train"), "val": load("val", drop=dup), "test": load("test")}


def write_raw(data):
    if (RAW / "dataset.json").exists():
        return
    for sub in ("imagesTr", "labelsTr", "imagesVal", "imagesTs"):
        (RAW / sub).mkdir(parents=True, exist_ok=True)
    for split, (imgs, masks, ids) in data.items():
        for img, m, i in zip(imgs, masks, ids):
            case = f"{split}_{i}"
            if split in ("train", "val"):
                cv2.imwrite(str(RAW / "imagesTr" / f"{case}_0000.png"), img)
                cv2.imwrite(str(RAW / "labelsTr" / f"{case}.png"), (m > 0).astype(np.uint8))
            if split in ("val", "test"):
                cv2.imwrite(str(RAW / ("imagesVal" if split == "val" else "imagesTs") / f"{case}_0000.png"), img)
    n = len(data["train"][2]) + len(data["val"][2])
    (RAW / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "angio"}, "labels": {"background": 0, "stenosis": 1},
        "numTraining": n, "file_ending": ".png"}, indent=1))


def write_trainers():
    import nnunetv2
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    params = list(inspect.signature(nnUNetTrainer.__init__).parameters.values())[1:]
    sig = ", ".join(str(p).replace("device(type='cuda')", "torch.device('cuda')") for p in params)
    call = ", ".join(p.name for p in params)
    tdir = Path(list(nnunetv2.__path__)[0]) / "training" / "nnUNetTrainer"  # el fork no tiene __init__.py
    bases = [("nnunetv2.training.nnUNetTrainer.nnUNetTrainer", "nnUNetTrainer")]
    bases += [(f"nnunetv2.training.nnUNetTrainer.{b}", b) for b in ("nnUNetTrainerUMambaBot", "nnUNetTrainerUMambaEnc")
              if (tdir / f"{b}.py").exists()]
    for module, base in bases:
        name = f"{base}P03"
        (tdir / f"{name}.py").write_text(TRAINER_TEMPLATE.format(module=module, base=base, name=name, sig=sig, call=call),
                                         encoding="utf-8")
        print("trainer:", name, flush=True)


def setup(planners):
    data = split_ids()
    write_raw(data)
    for i, pl in enumerate(planners):
        cmd = ["nnUNetv2_plan_and_preprocess", "-d", DS_ID, "-c", "2d", "-np", "4", "-pl", PLANNERS[pl][0]]
        sh(*cmd, *(["--verify_dataset_integrity"] if i == 0 else []))
    splits = [{"train": [f"train_{i}" for i in data["train"][2]], "val": [f"val_{i}" for i in data["val"][2]]}]
    (PRE / "splits_final.json").write_text(json.dumps(splits, indent=1))
    write_trainers()
    try:  # versiones antiguas (fork de U-Mamba): descomprimir una vez aquí y no en dos entrenamientos simultáneos
        from nnunetv2.training.dataloading.utils import unpack_dataset
        unpack_dataset(str(PRE / "nnUNetPlans_2d"), True, False, 4)
    except ImportError:
        pass


def read_probs(folder, ids, prefix):
    out = np.zeros((len(ids), 512, 512), np.float32)
    for k, i in enumerate(ids):
        out[k] = np.load(folder / f"{prefix}_{i}.npz")["probabilities"][1].reshape(512, 512)
    return out


def train(a):
    env = dict(os.environ, PAPER03_NNUNET_EPOCHS=str(a.epochs))
    if a.iters:
        env["PAPER03_NNUNET_ITERS"] = str(a.iters)
    plans = PLANNERS[a.planner][1]
    t0 = time.time()
    sh("nnUNetv2_train", DS_ID, "2d", "0", "-tr", a.trainer, "-p", plans, env=env)
    train_min = (time.time() - t0) / 60
    data = split_ids()
    out = RESULTS / "runs" / f"{a.tag}_r512_s0"
    out.mkdir(parents=True, exist_ok=True)
    pred = WORK / "nnunet_pred" / a.tag
    probs = {}
    for split, folder in (("val", "imagesVal"), ("test", "imagesTs")):
        sh("nnUNetv2_predict", "-i", RAW / folder, "-o", pred / split, "-d", DS_ID, "-c", "2d", "-f", "0",
           "-tr", a.trainer, "-p", plans, "--save_probabilities", "-npp", "2", "-nps", "2", env=env)
        probs[split] = read_probs(pred / split, data[split][2], split)
    va_y = data["val"][1].astype(bool)
    cuts = lesion_size_cuts(data["train"][1])
    p = probs["val"]
    res = {"config": {"tag": a.tag, "res": 512, "seed": 0, "epochs": a.epochs, "arch": a.trainer,
                      "planner": a.planner, "plans": plans, "framework": "nnunetv2", "tta": "mirroring (default nnU-Net)"},
           "train_min": train_min, "gpu": os.environ.get("PAPER03_GPU_NAME", ""), "n_val": len(p),
           "val_at512": evaluate(p > 0.5, va_y, cuts),
           "val_post": evaluate(postprocess(p, POST_THR, POST_MIN_AREA), va_y, cuts)}
    model_dir = WORK / "models" / f"{a.tag}_r512_s0"
    model_dir.mkdir(parents=True, exist_ok=True)
    src = Path(os.environ["nnUNet_results"]) / DS / f"{a.trainer}__{plans}__2d"
    for f in ("plans.json", "dataset.json", "dataset_fingerprint.json"):
        shutil.copy(src / f, model_dir / f)
    shutil.copy(src / "fold_0" / "checkpoint_final.pth", model_dir / "checkpoint_final.pth")
    for f in (src / "fold_0").glob("*"):
        if f.name == "progress.png" or f.name.startswith("training_log"):
            shutil.copy(f, out / f.name)
    np.save(model_dir / "test_probs_uint8.npy", np.round(probs["test"] * 255).astype(np.uint8))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    shutil.rmtree(pred, ignore_errors=True)
    m, mp = res["val_at512"], res["val_post"]
    print(f"FINAL px_f1={m['px_f1']:.4f} les_f1={m['les_f1']:.4f} | post px_f1={mp['px_f1']:.4f} "
          f"les_f1={mp['les_f1']:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "train"])
    ap.add_argument("--planners", default="default")
    ap.add_argument("--tag")
    ap.add_argument("--planner", default="default", choices=list(PLANNERS))
    ap.add_argument("--trainer", default="nnUNetTrainerP03")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--iters", type=int, default=0, help="iteraciones por época (solo pruebas rápidas)")
    a = ap.parse_args()
    setup(a.planners.split(",")) if a.cmd == "setup" else train(a)
