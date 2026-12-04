# Estado del arte en ARCADE-stenosis y plan E3 (2026-12-02)

## 1. Cómo trabajó cada referente

| Trabajo | F1 reportado | Métrica | Datos de entrenamiento | Método y trucos | Problemas para comparar |
|---|---|---|---|---|---|
| ARCADE baseline (Popov 2024) | 0.38 | Challenge | train | YOLOv8 | — |
| Bilal 2023 (5.º en el challenge) | 0.394 | Challenge | train | Ensamble | — |
| bhattarailab (2.º) | 0.5353 | Challenge, test oculto | train (+val?) | Mask R-CNN, backbone ConvNeXt-V2 | — |
| StenUNet (Lin 2023, 3.º), arXiv 2310.14961 | 0.5348 | **F1 por imagen, promediado** | No lo dice | nnU-Net + U-Net 2D de 7 etapas; filtrado homomórfico (+1.3 pts); rotación ±180°, escala 0.7–1.4, ruido y blur; BCE + "Dice" con forma de Jaccard; SGD 0.01, poly; **post-proceso que quita segmentos pequeños (+3.4 pts, la mayor ganancia)** | Ablación no ligada al test (53.00 frente a 53.48); 1 corrida; parámetros del post-proceso no publicados |
| SSASS (Lee 2023), arXiv 2311.10281 | 0.536 (0.520 sin pseudoetiquetas) | **F1 por instancia, promedio por imagen** | train (5-fold), selección en val | YOLOv8m-seg, 640 px, 300 épocas, aumento fuerte (volteo vertical y horizontal, rotación 30°, escala 0.5, cizalla); **pseudoetiquetas sobre las imágenes de `syntax` (+1.6 pts)** | 1 corrida; checkpoint elegido por pérdida de val |
| Iman 2026 (*Sci. Rep.*) | 0.615 | F1 de píxel | Partición distinta de la oficial | U-Net + WCE/Dice, 128 px | No se pudo leer de nuevo (muro de pago/captcha); su partición difiere de la oficial |
| Rostami 2024 (U-Mamba Bot), arXiv 2412.02568 | 0.688 | **Sin definir** (solo "media armónica de P y R") | **train+val (1200), 5-fold CV** | U-Mamba Bot/Enc, Swin-UMamba, 512 px | **No informa** preprocesamiento, aumento, pérdida, optimizador, épocas, post-proceso ni ensamble; no aclara si 0.688 es test o CV; "500M parámetros" no cuadra; 1 corrida |

**Lecturas clave:**
1. **Métricas distintas.** El challenge y sus participantes usaban un F1 **promediado por imagen o por instancia**; Iman usa F1 de píxel y Rostami no define la suya. Nuestro F1 medio por imagen en test es **0.640**, unos 10 puntos por encima del mejor del challenge (0.535). Hay que confirmar que nuestra agregación coincide con la del evaluador oficial; si es así, es un resultado fuerte para el paper.
2. **El 0.688 de Rostami no es un objetivo fiable.** No se puede reproducir con lo publicado, y con nuestro protocolo U-Mamba saca 0.611. Lo único concreto de su protocolo es **entrenar con train+val (1200 imágenes) en 5 folds**.
3. **Lo que la literatura sí documenta como útil:** post-proceso por tamaño (ya lo usamos), pseudoetiquetas sobre las imágenes de `syntax`, más datos (train+val), aumento geométrico fuerte y el entorno nnU-Net. Ninguna ganancia viene de "arquitectura nueva" con ablación sólida.

## 2. Modelos modernos candidatos

| Candidato | Evidencia | Encaje con estenosis (lesiones pequeñas, 512 px) | Prioridad |
|---|---|---|---|
| Encoder de SAM2 (Hiera) + decoder U-Net (estilo SAM2-UNet) | Los SAM con preentrenamiento médico son competitivos con nnU-Net en 2D (MedicoSAM); los modelos híbridos nnU-Net + SAM son la vía más usada | Bueno: Hiera es jerárquico (stride 4) y conserva detalle | **Alta** |
| DINOv3 (ViT-S/B) + adapter/decoder (Dino U-Net, SegDINO, MedDINOv3) | Iguala o supera a nnU-Net en órganos; en tumores solo empata; no escala bien en médico | Regular: con parches de 16 px, a 512 px quedan tokens de 32 × 32; necesita entrada de 768–1024 o un adapter multiescala | Media (un experimento) |
| ConvNeXt-V2 / SegFormer-B4/B5 / UPerNet (timm vía smp `tu-`) | El 2.º del challenge usó ConvNeXt-V2; SegFormer ya es nuestro mejor modelo | Bueno y barato de probar | **Alta** |
| nnU-Net ResEnc-L, MedNeXt con presupuesto largo | nnU-Net sigue siendo el más estable en lesiones | Bueno, pero caro en T4 | Media (E4) |
| Modelos de visión y lenguaje (ARIADNE, TubeMLLM) | Orientados a topología vascular y razonamiento | Bajo para segmentar la estenosis en sí | Baja |

## 3. Plan E3 (Kaggle, ~30 h de GPU por semana)

Principio: **cerrar todo en validación cruzada**; el test se usa una sola vez al final y se registra.

| Bloque | Cambio | Ganancia esperada | Coste aprox. (2×T4) |
|---|---|---|---|
| **E3a** | 5-fold CV sobre train+val deduplicado (1192 imágenes), entrenamiento más largo (~120 épocas), umbral y área elegidos con las predicciones fuera de fold, test = ensamble de los 5 folds | +1.5 a 3 pts (más datos + ensamble de folds) | SegFormer-B3 + U-Net R34: ~10–12 h |
| **E3b** | Pseudoetiquetas: el ensamble E3a predice sobre las imágenes de `syntax/train` y `syntax/val` y se reentrena. **Excluir `syntax/test`** (123 imágenes idénticas al test de stenosis) y cualquier casi duplicado del test | +1 a 2 pts (SSASS: +1.6) | ~6 h |
| **E3c** | Canal vascular: un modelo de vasos entrenado en `syntax/train` añade un canal de probabilidad (MRVG). Aporta novedad al paper | Incierta; podría mejorar los FP | ~4 h |
| **E3d** | Encoders modernos en el mismo protocolo: ConvNeXt-V2-B, SegFormer-B5, Hiera de SAM2 + U-Net, DINOv3 ViT-S a 1024 px | Incierta; sirve para el mensaje "¿importa la arquitectura?" | ~8 h (1 fold de prueba y luego 5) |
| Transversal | **Guardar las probabilidades por imagen** de las predicciones fuera de fold y de test (necesario para el bootstrap) y calcular también el F1 tipo challenge | — | — |

Riesgos:
- Fugas en las pseudoetiquetas a través de `syntax/test`; hay que filtrar con md5 y pHash.
- Cuota de Kaggle.
- Al entrenar con train+val ya no queda una validación separada; la selección se hace solo con las predicciones fuera de fold.

## Fuentes
- Rostami et al. 2024 — https://arxiv.org/abs/2412.02568
- StenUNet — https://arxiv.org/abs/2310.14961
- SSASS — https://arxiv.org/abs/2311.10281
- ARCADE stenosis, 2.º puesto — https://github.com/bhattarailab/ARCADE-stenosis
- Iman et al. 2026 — https://www.nature.com/articles/s41598-026-57585-0
- MedDINOv3 — https://arxiv.org/abs/2509.02379 ; Dino U-Net — https://arxiv.org/abs/2508.20909 ; SegDINO — https://arxiv.org/abs/2606.17972 ; benchmark DINOv3 médico — https://arxiv.org/abs/2509.06467
- MedicoSAM — https://arxiv.org/abs/2501.11734 ; MedSAM2 — https://arxiv.org/abs/2504.03600
