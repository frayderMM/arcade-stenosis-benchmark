# Protocolo experimental

Este documento fija las reglas que comparten todos los experimentos: datos, particiones, métricas, post-proceso y uso del conjunto de test. Lo que aquí se describe sirve de base para la sección *Métodos* del artículo.

## 1. Datos

- **Fuente:** ARCADE, subconjunto `stenosis` (Zenodo 10390295, `arcade.zip`). Las imágenes son PNG de 512 × 512 en escala de grises y las anotaciones son polígonos COCO; la estenosis corresponde a `category_id = 26`.
- **Partición:** la oficial del ZIP, con 1000 imágenes de train, 200 de val y 300 de test. Se verificó que coincide con la del artículo descriptor (Popov et al., 2024).
- **Conversión:** `code/prepare_data.py` rasteriza los polígonos a máscaras binarias 512 × 512 y guarda `images.npy`, `masks.npy` e `ids.json` por split.
- **Integridad entre entornos:** `code/verify_data.py make` escribe el md5 de cada archivo fuente y de cada máscara generada en `results/arcade_manifest.json`. En Kaggle, `verify_data.py check` recalcula esos md5 y aborta ante cualquier diferencia. Así se garantiza que local y Kaggle usan exactamente los mismos datos.

### Auditoría del dataset (Fase 0)

| Hallazgo | Consecuencia en el protocolo |
|---|---|
| 1 imagen de val idéntica (md5) y 9 casi idénticas (pHash ≤ 6) a imágenes de train | Se usa la **val limpia**: se excluyen 8 imágenes de val (lista en `results/val_duplicates.json`) y quedan **n = 192**. |
| 3 duplicados exactos dentro de train | No se modifican; solo afectan al peso efectivo de esas imágenes. |
| 123 imágenes de `stenosis/test` son idénticas a imágenes de `syntax/test`, y ~259 pares `stenosis/train` ≈ `syntax/train` | Existen máscaras vasculares "emparejadas" parciales. **No** hay casi-duplicados entre `stenosis/test` y `syntax/train`, así que un modelo vascular entrenado en `syntax/train` no filtra información del test (relevante para E3/MRVG). |
| Desplazamiento entre splits: en test las lesiones son más grandes (mediana de 1582 px frente a 983 en train) y el 77 % de las imágenes tiene una sola lesión (58 % en train) | Las métricas de val y de test no son intercambiables. El recall por lesión es sistemáticamente más alto en test. Se reporta el recall estratificado por tamaño. |

## 2. Métricas (`code/metrics.py`)

Todas se calculan a **512 × 512 contra la máscara original**. Si un modelo trabaja a otra resolución, su predicción se reescala antes de evaluar.

| Métrica | Definición |
|---|---|
| **F1 píxel** (métrica principal; equivale al Dice global) | Micro: TP, FP y FN acumulados sobre todos los píxeles del split. Es la métrica comparable con Iman et al. (2026) y, según su descripción, con Rostami et al. (2024). |
| IoU píxel | Micro, igual que el F1. |
| F1 medio por imagen | Macro: F1 de cada imagen, promediado. Si la verdad y la predicción están vacías, la imagen cuenta F1 = 1. Es el estilo del challenge ARCADE. |
| F1, precisión y recall **por lesión** | Lesiones = componentes conexas con conectividad 8. Una lesión GT está detectada si alguna componente predicha tiene IoU ≥ 0.1 con ella. Una componente predicha es FP si no alcanza ese IoU con ninguna lesión. |
| Recall por tamaño | Por terciles del área de la lesión GT (pequeña, mediana, grande), con cortes fijos calculados en train. |
| FP/img | Componentes predichas falsas por imagen. |

La implementación de la correspondencia por lesión usa una tabla de contingencia de etiquetas, de coste O(píxeles). Se verificó que da resultados idénticos a la comparación máscara a máscara, con una diferencia máxima de 0.

## 3. Entrenamiento común (`code/train.py`)

- **Pérdida:** BCE ponderada (`pos_weight`) + Dice suave, igual que en Iman et al.
- **Optimizador:** AdamW (weight decay 1e-4), OneCycle con 5 % de calentamiento, precisión mixta y batch 8 (4 en MedNeXt por memoria).
- **Aumento en GPU:** transformación afín (rotación ±15°, escala 0.9–1.1, traslación ±5 %), brillo, contraste y gamma; volteo horizontal opcional (`--hflip`).
- **Sin selección de checkpoint:** se evalúa la última época para que val no quede sesgada. Con `--ema` se evalúan los pesos promediados (EMA 0.999).
- **Semillas:** controlan la inicialización, el orden de los datos y el aumento.
- **nnU-Net v2 / U-Mamba (`code/nnunet_run.py`):** se usa su pipeline nativo (planificación automática, aumento y pérdida propios), con el mismo split train → val limpia. El conjunto `imagesTr` incluye val, pero `splits_final.json` define un único fold: train → val limpia. La inferencia usa el TTA por espejo de nnU-Net y la evaluación pasa por nuestras métricas.

### Presupuesto igualado (E2)

Todas las arquitecturas de E2 ven **60 000 muestras de entrenamiento**: 60 épocas × 1000 imágenes en nuestro pipeline, o 20 épocas de nnU-Net × 250 iteraciones × batch 12. nnU-Net y U-Mamba suelen entrenarse 1000 épocas. Esta reducción es una **limitación declarada**, necesaria para caber en la cuota de Kaggle.

## 4. Post-proceso

- **Modelo individual:** umbral 0.4 y eliminación de componentes de menos de 300 px. Se fijó en val con los modelos E1 (`results/E1_val_postproc.json`) y desde entonces se aplica igual a todos los modelos.
- **Ensambles:** se promedian probabilidades con TTA de volteo horizontal. El umbral y el área mínima se eligen en val mediante una grilla, maximizando F1 píxel + F1 lesión.

## 5. Uso del conjunto de test

- El test **solo** evalúa configuraciones ya cerradas en val: modelo, umbral, área y composición del ensamble.
- Ninguna cifra de test se usa para tomar decisiones de diseño posteriores.
- Cada uso queda registrado con fecha y alcance en `results/test_usage_log.md`. A la fecha hay 4 usos: E1, E1b, E2 y U-Mamba.
- Los modelos de nnU-Net y U-Mamba guardan probabilidades de test (`test_probs_uint8.npy`) durante el entrenamiento, pero no calculan métricas hasta que se decide evaluarlos.

## 6. Comparación con la literatura

Solo se comparan cifras con la misma partición (test oficial de 300 imágenes) y una métrica equivalente (F1 píxel). Cuando un trabajo no define bien su protocolo, se indica explícitamente. Por ejemplo, Rostami et al. (2024) no definen la agregación del F1 ni reportan épocas, y entrenan con validación cruzada de 5 folds sobre train + val.

## 7. Entorno

| | Local | Kaggle |
|---|---|---|
| GPU | RTX 4050 Laptop 6 GB | 2 × Tesla T4 16 GB (≈ 4 veces más rápida que la 4050) |
| Software | Python 3.13 (venv `~/venvs/paper03`), torch 2.12, nnunetv2 2.8.1, monai 1.5.2 | Python 3.13.15, torch 2.11.0+cu128, numpy 2.1.3; smp, monai 1.5.2 y einops se instalan en el kernel |
| U-Mamba | — | Fork de nnU-Net 2.1.1 (commit `28459e3`), mamba-ssm 2.3.2.post1 y causal-conv1d 1.7.0 compilados para sm_75 (dataset privado `fraydermm/paper03-wheels`) |
