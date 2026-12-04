#!/usr/bin/env bash
# Descarga la salida del kernel y fusiona results/runs y results/logs con los resultados locales.
# Los modelos (.pt y carpetas de nnU-Net/U-Mamba) quedan fuera de OneDrive, en ~/paper03_work/models.
# Uso: bash kaggle/pull.sh <usuario_kaggle> [nombre_kernel]
set -euo pipefail
USER_K="$1"; KNAME="${2:-paper03-e1b}"
P="$(cd "$(dirname "$0")/.." && pwd)"
KG="$HOME/venvs/paper03/Scripts/kaggle"
OUT="$HOME/paper03_work/kaggle/output"

"$KG" kernels status "$USER_K/$KNAME"
rm -rf "$OUT"; mkdir -p "$OUT"
"$KG" kernels output "$USER_K/$KNAME" -p "$OUT"
mkdir -p "$P/results/runs" "$P/results/logs" "$HOME/paper03_work/models"
cp -r "$OUT"/results/runs/* "$P/results/runs/"
cp "$OUT"/results/logs/*.log "$P/results/logs/" 2>/dev/null || true
cp "$OUT"/models/*.pt "$HOME/paper03_work/models/" 2>/dev/null || true
mkdir -p "$HOME/paper03_work/preds" && cp "$OUT"/preds/* "$HOME/paper03_work/preds/" 2>/dev/null || true  # E3: probabilidades OOF/test
for d in "$OUT"/models/*/; do [ -d "$d" ] && cp -r "$d" "$HOME/paper03_work/models/"; done  # nnU-Net / U-Mamba
PYTHONIOENCODING=utf-8 "$HOME/venvs/paper03/Scripts/python" "$P/code/summarize.py"
