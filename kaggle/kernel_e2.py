"""Kernel E2/E3 de Paper03: corridas en etapas aisladas (si una falla, las demás siguen).
E3: con CONFIG["clean_patch"] se aplican las etiquetas limpias; train.py --folds guarda probabilidades en preds/.

push_e2.sh antepone a este archivo una línea CONFIG = {...} con:
  stages      : subconjunto ordenado de ["smp", "nnunet", "umamba"]
  smp_jobs    : trabajos de train.py (nuestro pipeline: encoders smp, SegFormer, MONAI y redes vendorizadas)
  nnunet_jobs : trabajos de nnunet_run.py con nnU-Net v2 oficial (planes por defecto y ResEnc-M)
  umamba_jobs : trabajos de nnunet_run.py con el fork de U-Mamba (nnU-Net 2.1.1 + Mamba)
  n_proc_da   : procesos de aumento de datos por entrenamiento de nnU-Net (Kaggle tiene 4 CPU)
Salida en /kaggle/working/: results/ (runs, logs, e2_status.json, resumen.md) y models/.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
UMAMBA_REPO, UMAMBA_COMMIT = "https://github.com/bowang-lab/U-Mamba.git", "28459e33ca03769800dd35e23c6e62491d1925b5"

arcade = next(p.parents[3] for p in INPUT.rglob("stenosis/train/annotations/train.json"))
code_src = next(INPUT.rglob("run_jobs.py")).parent
code = WORK / "code"
shutil.copytree(code_src, code, dirs_exist_ok=True)
results = WORK / "results"
results.mkdir(exist_ok=True)
NN = WORK / "nnunet"
env = dict(os.environ,
           PAPER03_ARCADE=str(arcade), PAPER03_DATA=str(WORK / "data" / "stenosis"), PAPER03_WORK=str(WORK),
           PAPER03_RESULTS=str(results), PAPER03_CODE=str(code),
           PAPER03_DUPLICATES=str(code / "val_duplicates.json"), PAPER03_CLEAN_DATA=str(WORK / "data" / "stenosis_clean"),
           PAPER03_EXCLUDE=str(code / "exclude.json"), PAPER03_MANIFEST=str(code / "arcade_manifest.json"),
           PAPER03_SESSION_H=str(CONFIG.get("session_h", 11.5)), PAPER03_MIN_LEFT_H=str(CONFIG.get("min_left_h", 0.5)),
           nnUNet_raw=str(NN / "raw"), nnUNet_compile="f", nnUNet_n_proc_DA=str(CONFIG.get("n_proc_da", 2)),
           PAPER03_T0=str(time.time()), TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")  # el fork 2.1.1 de U-Mamba usa torch.load con objetos no tensoriales


def run(cmd, extra=None, check=True):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run([str(c) for c in cmd], env=env | (extra or {}), check=check).returncode


def pip(*args, extra=None):
    run([sys.executable, "-m", "pip", "install", "-q", *args], extra)


def versions():
    run([sys.executable, "-c", "import torch, numpy, sys; print('python', sys.version.split()[0], '| torch', torch.__version__,"
         " '| cuda', torch.version.cuda, '| numpy', numpy.__version__, '| GPUs',"
         " [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"], check=False)


def stage_smp():
    run([sys.executable, code / "run_jobs.py"], {"PAPER03_JOBS": json.dumps(CONFIG["smp_jobs"])})


def nnunet_stage(name, jobs, planners):
    extra = {"nnUNet_preprocessed": str(NN / name / "pre"), "nnUNet_results": str(NN / name / "res")}
    run([sys.executable, code / "nnunet_run.py", "setup", "--planners", planners], extra)
    run([sys.executable, code / "run_jobs.py"], extra | {"PAPER03_JOBS": json.dumps(jobs)})


def stage_nnunet():
    pip("nnunetv2==2.8.1")
    nnunet_stage("v2", CONFIG["nnunet_jobs"], "default,resencm")


def stage_umamba():
    run([sys.executable, "-m", "pip", "uninstall", "-y", "nnunetv2"], check=False)
    build = {"MAX_JOBS": "4", "TORCH_CUDA_ARCH_LIST": "7.5"}  # solo la arquitectura de la T4, compila más rápido
    wheels = sorted(INPUT.rglob("mamba_ssm-*.whl")) + sorted(INPUT.rglob("causal_conv1d-*.whl"))
    if not wheels:  # compilar (~1 h en Kaggle) y dejar las ruedas en la salida para reutilizarlas
        whl = WORK / "wheels"
        run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "--no-build-isolation", "-w", whl,
             "causal-conv1d>=1.2.0", "mamba-ssm"], build)
        wheels = sorted(whl.glob("*.whl"))
    pip("--no-deps", *wheels)
    pip("einops", "transformers", "ninja")  # dependencias de mamba-ssm
    src = WORK / "umamba_src"
    run(["git", "clone", "-q", UMAMBA_REPO, src])
    run(["git", "-C", src, "checkout", "-q", UMAMBA_COMMIT])
    paths = src / "umamba" / "nnunetv2" / "paths.py"  # el fork fija rutas dentro del repo; usar las del entorno
    s = paths.read_text()
    for v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        s = s.replace(f"join(base, '{v}') # os.environ.get('{v}')", f"os.environ.get('{v}')")
    paths.write_text(s)
    polylr = src / "umamba" / "nnunetv2" / "training" / "lr_scheduler" / "polylr.py"  # torch>=2.7 ya no acepta verbose
    polylr.write_text(polylr.read_text().replace("current_step if current_step is not None else -1, False)",
                                                 "current_step if current_step is not None else -1)"))
    pip("--no-deps", src / "umamba")  # instalación normal: en modo editable nnU-Net no encuentra sus propias clases
    pip("acvl-utils==0.2", "dynamic-network-architectures==0.2", "batchgenerators==0.25.1", "medpy", "SimpleITK",
        "dicom2nifti", "yacs", "imagecodecs", "nibabel", "graphviz", "tifffile", "seaborn")
    run([sys.executable, "-c", "import mamba_ssm, nnunetv2; print('mamba_ssm', mamba_ssm.__version__, '| nnunetv2', list(nnunetv2.__path__))"])
    nnunet_stage("umamba", CONFIG.get("umamba_smoke", []), "default")  # prueba corta antes de las corridas largas
    for job in CONFIG.get("umamba_smoke", []):
        run_dir = results / "runs" / f"{job[job.index('--tag') + 1]}_r512_s0"
        if not (run_dir / "results.json").exists():
            raise RuntimeError(f"falló la prueba corta {run_dir.name}; no se lanzan las corridas largas")
        shutil.rmtree(run_dir)
        shutil.rmtree(WORK / "models" / run_dir.name, ignore_errors=True)
    run([sys.executable, code / "run_jobs.py"], {"nnUNet_preprocessed": str(NN / "umamba" / "pre"),
         "nnUNet_results": str(NN / "umamba" / "res"), "PAPER03_JOBS": json.dumps(CONFIG["umamba_jobs"])})


STAGES = {"smp": stage_smp, "nnunet": stage_nnunet, "umamba": stage_umamba}

import torch  # noqa: E402

if not torch.cuda.is_available():
    sys.exit("ERROR: la sesión no tiene GPU (revisar acelerador y verificación telefónica de la cuenta)")
env["PAPER03_GPU_NAME"] = torch.cuda.get_device_name(0)
versions()
print("CONFIG:", json.dumps(CONFIG), flush=True)
for mod, req in (("segmentation_models_pytorch", "segmentation-models-pytorch"), ("monai", "monai==1.5.2"), ("einops", "einops")):
    try:
        __import__(mod)
    except ImportError:  # requiere internet activado en el kernel
        pip(req)
run([sys.executable, code / "prepare_data.py", "--masks-only"])
run([sys.executable, code / "verify_data.py", "check"])
if CONFIG.get("clean_patch"):  # E3: etiquetas limpias de train/val (code/clean_data.py); el test no cambia
    run([sys.executable, code / "apply_clean.py", code / CONFIG["clean_patch"]])
if CONFIG.get("pseudo_meta"):  # E3b: las imágenes de syntax usadas deben ser idénticas a las locales (md5)
    import hashlib
    md5 = json.loads((code / CONFIG["pseudo_meta"]).read_text())["md5"]
    bad = [k for k, h in md5.items()
           if hashlib.md5((arcade / "syntax" / k.split("__")[0] / "images" / k.split("__")[1]).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"ERROR: {len(bad)} imágenes de syntax difieren de las locales, p. ej. {bad[:3]}")
    print(f"syntax verificado: {len(md5)} imágenes con md5 idéntico", flush=True)

status, t_all = {}, time.time()
for st in CONFIG["stages"]:
    t = time.time()
    try:
        STAGES[st]()
        status[st] = "ok"
    except Exception as e:  # una etapa rota no debe impedir las siguientes
        traceback.print_exc()
        status[st] = f"ERROR: {e}"
    status[st + "_min"] = round((time.time() - t) / 60, 1)
    print(f"=== etapa {st}: {status[st]} ({status[st + '_min']} min)", flush=True)
(results / "e2_status.json").write_text(json.dumps(status, indent=1))
run([sys.executable, code / "summarize.py"], check=False)
print(f"Kernel completo en {(time.time() - t_all) / 3600:.2f} h | {status}", flush=True)
for tmp in (WORK / "data", WORK / "cache", NN, WORK / "umamba_src", WORK / "nnunet_pred"):  # no incluir intermedios
    shutil.rmtree(tmp, ignore_errors=True)
