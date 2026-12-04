#!/usr/bin/env bash
# Sube el código como dataset privado y lanza el kernel en Kaggle (GPU T4 x2).
# Los datos se toman de la copia pública de ARCADE en Kaggle y se verifican por md5 dentro del kernel.
# Uso: bash kaggle/push.sh <usuario_kaggle> [nombre_kernel]   (por defecto paper03-e1b)
# Requiere el token en ~/.kaggle/access_token.
set -euo pipefail
USER_K="$1"; KNAME="${2:-paper03-e1b}"
P="$(cd "$(dirname "$0")/.." && pwd)"
K="$HOME/paper03_work/kaggle"
KG="$HOME/venvs/paper03/Scripts/kaggle"
mkdir -p "$K/code_ds" "$K/kernel"

cp "$P"/code/{train.py,metrics.py,summarize.py,prepare_data.py,verify_data.py,channels.py} "$P/kaggle/run_jobs.py" \
   "$P/results/val_duplicates.json" "$P/results/arcade_manifest.json" "$K/code_ds/"
cp "$P/kaggle/kernel.py" "$K/kernel/"
cat > "$K/code_ds/dataset-metadata.json" <<EOF
{"title": "paper03-code", "id": "$USER_K/paper03-code", "licenses": [{"name": "other"}]}
EOF
cat > "$K/kernel/kernel-metadata.json" <<EOF
{"id": "$USER_K/$KNAME", "title": "$KNAME", "code_file": "kernel.py",
 "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": true,
 "enable_internet": true,
 "dataset_sources": ["nikitamanaenkov/annotated-x-ray-angiography-dataset", "$USER_K/paper03-code"],
 "competition_sources": [], "kernel_sources": []}
EOF

if "$KG" datasets status "$USER_K/paper03-code" >/dev/null 2>&1; then
  "$KG" datasets version -p "$K/code_ds" -m "actualización de código"
  sleep 90  # el estado "ready" puede corresponder aún a la versión anterior
else
  "$KG" datasets create -p "$K/code_ds"   # privado por defecto
fi
until "$KG" datasets status "$USER_K/paper03-code" 2>/dev/null | grep -qi ready; do echo "procesando código..."; sleep 15; done

"$KG" kernels push -p "$K/kernel" --accelerator NvidiaTeslaT4
echo "Kernel: https://www.kaggle.com/code/$USER_K/$KNAME"
