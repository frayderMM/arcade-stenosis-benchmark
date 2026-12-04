"""Kernel de Kaggle para Paper03: entrena la cola de run_jobs.py.

Datasets de entrada:
  - nikitamanaenkov/annotated-x-ray-angiography-dataset : copia pública de ARCADE (PNG + COCO)
  - <usuario>/paper03-code (privado) : código, val_duplicates.json y arcade_manifest.json
Pasos: 1) máscaras con prepare_data.py --masks-only  2) verificación md5 contra la copia local
       3) cola de entrenamiento  4) resumen.
Salida en /kaggle/working/: results/ (runs, logs, E1_resumen.md) y models/.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")

arcade = next(p.parents[3] for p in INPUT.rglob("stenosis/train/annotations/train.json"))
code_src = next(INPUT.rglob("run_jobs.py")).parent
code = WORK / "code"
shutil.copytree(code_src, code, dirs_exist_ok=True)
results = WORK / "results"
results.mkdir(exist_ok=True)

env = dict(os.environ,
           PAPER03_ARCADE=str(arcade), PAPER03_DATA=str(WORK / "data" / "stenosis"), PAPER03_WORK=str(WORK),
           PAPER03_RESULTS=str(results), PAPER03_CODE=str(code),
           PAPER03_DUPLICATES=str(code / "val_duplicates.json"), PAPER03_MANIFEST=str(code / "arcade_manifest.json"))
print("ARCADE:", arcade, "| código:", code_src, flush=True)
import torch  # noqa: E402

if not torch.cuda.is_available():
    sys.exit("ERROR: la sesión no tiene GPU (revisar acelerador y verificación telefónica de la cuenta)")
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
try:
    import segmentation_models_pytorch  # noqa: F401
except ImportError:  # requiere internet activado en el kernel
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)

for step in (["prepare_data.py", "--masks-only"], ["verify_data.py", "check"], ["channels.py", "ch3"],
             ["run_jobs.py"], ["summarize.py"]):
    subprocess.run([sys.executable, str(code / step[0]), *step[1:]], env=env, check=True)
for tmp in ("data", "cache"):  # no incluir arrays intermedios (~2 GB) en la salida del kernel
    shutil.rmtree(WORK / tmp, ignore_errors=True)
