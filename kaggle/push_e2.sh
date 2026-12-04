#!/usr/bin/env bash
# Sube el código (dataset privado paper03-code) y lanza un kernel E2 con la configuración dada (GPU T4 x2).
# Uso: bash kaggle/push_e2.sh <usuario_kaggle> <nombre_kernel> <config.json> [dataset_extra ...]
# (p. ej. usuario/paper03-wheels con las ruedas de mamba-ssm ya compiladas)
set -euo pipefail
USER_K="$1"; KNAME="$2"; CFG="$3"; shift 3
EXTRA=""; for d in "$@"; do EXTRA="$EXTRA, \"$d\""; done
P="$(cd "$(dirname "$0")/.." && pwd)"
K="$HOME/paper03_work/kaggle"
KG="$HOME/venvs/paper03/Scripts/kaggle"
PY="$HOME/venvs/paper03/Scripts/python"
rm -rf "$K/code_ds" "$K/kernel_$KNAME"; mkdir -p "$K/code_ds" "$K/kernel_$KNAME"
# El CLI de Kaggle en Windows guarda el estado de las subidas en %TEMP%\.kaggle-uploads\<ruta> y falla si esa carpeta
# no existe (Windows limpia %TEMP%); se crea antes de subir.
if command -v cygpath >/dev/null && [ -n "${LOCALAPPDATA:-}" ]; then
  mkdir -p "$(cygpath -m "$LOCALAPPDATA")/Temp/.kaggle-uploads/$(cygpath -m "$K" | sed 's/^\([A-Za-z]\):/\1_/')"
fi

cp "$P"/code/{train.py,metrics.py,summarize.py,prepare_data.py,verify_data.py,channels.py,nnunet_run.py} \
   "$P/kaggle/run_jobs.py" "$P/results/val_duplicates.json" "$P/results/arcade_manifest.json" "$K/code_ds/"
cp "$P/code/apply_clean.py" "$P"/results/data_cleaning/{folds.json,clean_patch.npz,exclude.json} "$K/code_ds/"
[ -f "$P/results/pseudo/pseudo_labels.npz" ] && cp "$P"/results/pseudo/{pseudo_labels.npz,pseudo_meta.json} "$K/code_ds/"
cp "$P"/code/vendor_*.py "$K/code_ds/"
"$PY" -c "import json,sys; print('CONFIG = ' + repr(json.load(open(sys.argv[1], encoding='utf-8'))))" "$CFG" \
  > "$K/kernel_$KNAME/kernel.py"
cat "$P/kaggle/kernel_e2.py" >> "$K/kernel_$KNAME/kernel.py"
cat > "$K/code_ds/dataset-metadata.json" <<EOF
{"title": "paper03-code", "id": "$USER_K/paper03-code", "licenses": [{"name": "other"}]}
EOF
cat > "$K/kernel_$KNAME/kernel-metadata.json" <<EOF
{"id": "$USER_K/$KNAME", "title": "$KNAME", "code_file": "kernel.py",
 "language": "python", "kernel_type": "script", "is_private": true, "enable_gpu": true,
 "enable_internet": true,
 "dataset_sources": ["nikitamanaenkov/annotated-x-ray-angiography-dataset", "$USER_K/paper03-code"$EXTRA],
 "competition_sources": [], "kernel_sources": []}
EOF

"$KG" datasets version -p "$K/code_ds" -m "$KNAME"
sleep 90  # el estado "ready" puede corresponder aún a la versión anterior
until "$KG" datasets status "$USER_K/paper03-code" 2>/dev/null | grep -qi ready; do echo "procesando código..."; sleep 15; done
"$KG" kernels push -p "$K/kernel_$KNAME" --accelerator NvidiaTeslaT4
echo "Kernel: https://www.kaggle.com/code/$USER_K/$KNAME"
