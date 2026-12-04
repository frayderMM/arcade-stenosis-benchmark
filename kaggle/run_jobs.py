"""Orquestador para Kaggle: reparte una cola de corridas de train.py entre las GPU disponibles.

- Cada GPU ejecuta un trabajo a la vez (CUDA_VISIBLE_DEVICES).
- Cada trabajo escribe sus resultados al terminar, así una sesión cortada no pierde lo ya hecho.
- No lanza trabajos nuevos si queda menos de MIN_LEFT_H del presupuesto de la sesión.
- Los trabajos que ya tienen results.json en la salida se omiten (permite reanudar).

La cola se define en JOBS (lista de argumentos para train.py) o en PAPER03_JOBS (JSON). Si un trabajo empieza por
un script .py (p. ej. nnunet_run.py) se ejecuta ese script en lugar de train.py.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

SESSION_H = float(os.environ.get("PAPER03_SESSION_H", 11.5))   # Kaggle corta las sesiones de GPU a las ~12 h
MIN_LEFT_H = float(os.environ.get("PAPER03_MIN_LEFT_H", 2.5))  # no empezar un trabajo si no cabe una corrida

# Cola E1b (512 px, 100 épocas, encoder ResNet34 preentrenado + EMA): cadena incremental de mejoras.
# Primero la semilla 0 de cada variante, para tener al menos una corrida de todas si la sesión se corta.
E1B = {
    "E1b_r34":              ["--pos_weight", "10"],
    "E1b_r34_pw3":          ["--pos_weight", "3"],
    "E1b_r34_pw3_flip":     ["--pos_weight", "3", "--hflip"],
    "E1b_r34_pw3_flip_ch3": ["--pos_weight", "3", "--hflip", "--channels", "ch3"],
}
JOBS = [["--res", "512", "--seed", str(s), "--epochs", "100", "--lr", "5e-4", "--arch", "r34", "--ema",
         "--tag", tag, *extra] for s in (0, 1) for tag, extra in E1B.items()]


def run_name(args, tag="E1_unet"):
    """Mismo nombre que usa train.py; los flags sin valor (--ema, --hflip) no rompen el emparejado."""
    def val(flag, default=None):
        return args[args.index(flag) + 1] if flag in args else default
    return f"{val('--tag', tag)}_r{val('--res', '512')}_s{val('--seed', '0')}"


def report(results, name):
    """Resume en el log principal las métricas de val de una corrida terminada."""
    f = results / "runs" / name / "results.json"
    if not f.exists():
        return "sin results.json"
    r = json.loads(f.read_text())
    a, p = r["val_at512"], r["val_post"] if "val_post" in r else {}
    return (f"val px_f1={a['px_f1']:.4f} les_f1={a['les_f1']:.4f} fp/img={a['fp_per_img']:.2f}"
            + (f" | post px_f1={p['px_f1']:.4f} les_f1={p['les_f1']:.4f} fp/img={p['fp_per_img']:.2f}" if p else "")
            + f" | {r['train_min']:.0f} min")


def main():
    code = Path(os.environ["PAPER03_CODE"])
    results = Path(os.environ["PAPER03_RESULTS"])
    logs = results / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    jobs = json.loads(os.environ["PAPER03_JOBS"]) if "PAPER03_JOBS" in os.environ else JOBS
    queue = [j for j in jobs if not (results / "runs" / run_name(j) / "results.json").exists()]
    n_gpu = torch.cuda.device_count()
    print(f"GPUs: {n_gpu} x {torch.cuda.get_device_name(0)} | trabajos pendientes: {len(queue)}", flush=True)

    t0, running = float(os.environ.get("PAPER03_T0", time.time())), {}  # inicio de la sesión, no de esta cola
    while queue or running:
        for gpu in range(n_gpu):
            p = running.get(gpu)
            if p is not None and p[0].poll() is not None:
                print(f"[GPU{gpu}] terminó {p[1]} (código {p[0].returncode}) "
                      f"a las {(time.time() - t0) / 3600:.2f} h | {report(results, p[1])}", flush=True)
                running.pop(gpu)
            if gpu not in running and queue:
                if (time.time() - t0) / 3600 > SESSION_H - MIN_LEFT_H:
                    print(f"Presupuesto de sesión casi agotado; quedan {len(queue)} trabajos sin lanzar", flush=True)
                    queue.clear()
                    break
                job = queue.pop(0)
                name = run_name(job)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
                log = open(logs / f"{name}.log", "w")
                script, args = (job[0], job[1:]) if job[0].endswith(".py") else ("train.py", job)
                proc = subprocess.Popen([sys.executable, str(code / script), *args],
                                        cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (proc, name)
                print(f"[GPU{gpu}] lanzado {name}", flush=True)
        time.sleep(30)
    print(f"Listo en {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
