# Bitácora del proceso

Registro cronológico de lo que se hizo, por qué y qué problemas aparecieron. Las cifras completas están en `results/tablas_resultados.md`, que genera `code/make_tables.py`.

> **Nomenclatura.** Los identificadores de corrida (E1, E1b, E2) no coinciden uno a uno con la tabla de ablaciones de la propuesta (`01_propuesta_investigacion.md`, §8 Fase 6). La correspondencia es:
>
> | Corrida | Propuesta | Pregunta |
> |---|---|---|
> | E1 | E0 + E1 | Reproducir la U-Net de Iman et al. y medir el efecto de la resolución (128/256/512) |
> | E1b | (nuevo) | Llevar el baseline U-Net a un nivel competitivo: encoder preentrenado, EMA, pos_weight, volteo, canales extra |
> | E2 | E2 ampliado | nnU-Net v2 y 12 arquitecturas modernas con el mismo presupuesto |
> | pendiente | E3–E6 | Pérdidas, hard mining, guía vascular (MRVG) |

---

## Fase 0 — Auditoría del dataset (2026-10-22)

- Se descargó `arcade.zip` desde Zenodo y se confirmó la partición oficial 1000/200/300 de `stenosis`, con imágenes de 512 × 512.
- Se buscaron duplicados exactos (md5) y casi exactos (pHash) dentro de cada tarea y entre tareas. Los hallazgos están en `02_protocolo.md` §1.
- **Decisiones tomadas:**
  - Usar una val limpia (n = 192).
  - Estratificar las métricas por tamaño de lesión.
  - No suponer que las máscaras vasculares no existen para las imágenes de `stenosis`: hay pares emparejados parciales, útiles más adelante como oráculo para E3.

## E1 — U-Net desde cero y efecto de la resolución (2026-10-31)

**Configuración:**
- U-Net (base 32, 7.8M parámetros) entrenada desde cero, con WCE + Dice y `pos_weight` 10.
- 50 épocas, lr 1e-3, a 128, 256 y 512 px, con 3 semillas por resolución (9 modelos).
- Se entrenó en local (RTX 4050) y en Kaggle (T4), con la cola gestionada por `kaggle/kernel.py` y `kaggle/run_jobs.py`.

**Resultados:**

| | 128 px | 256 px | 512 px |
|---|---|---|---|
| F1 píxel, val | 0.556 | 0.592 | 0.587 |
| F1 píxel, test | 0.572 | 0.584 | 0.581 |

- A 512 px el modelo encuentra más lesiones pequeñas (recall en test 0.76 frente a 0.69 a 128 px), pero produce más falsos positivos (1.63 por imagen frente a 1.16).
- **H1 se sostiene parcialmente:** la resolución mejora la detección de lesiones pequeñas, pero no el F1 píxel de 256 a 512 px.
- Nuestra U-Net a 128 px (0.572 en test) queda 4 puntos por debajo de lo publicado por Iman et al. (0.615).
- **Análisis en val (`code/analyze_val.py`):** los FP son sobre todo componentes pequeñas y de baja confianza. De ahí sale el post-proceso fijo de umbral 0.4 y área mínima 300 px (`results/E1_val_postproc.json`).
- **Test:** primer uso, registrado (`code/eval_test.py`).

## E1b — Mejoras del baseline U-Net (2026-10-31)

Se probó una cadena incremental de mejoras sobre una U-Net con encoder ResNet34 preentrenado en ImageNet (smp), EMA, 512 px, 100 épocas y lr 5e-4, con 2 semillas por configuración.

| Paso | Cambio | F1 píxel en val, con post-proceso |
|---|---|---|
| E1b_r34 | Encoder preentrenado + EMA (`pos_weight` 10) | 0.618 ± 0.008 |
| E1b_r34_pw3 | `pos_weight` 3 | 0.617 ± 0.003 |
| E1b_r34_pw3_flip | + volteo horizontal | **0.623 ± 0.003** |
| E1b_r34_pw3_flip_ch3 | + canales CLAHE y Frangi (`code/channels.py`) | 0.623 ± 0.012 |

- El salto grande viene del encoder preentrenado: de 0.587 a 0.618.
- `pos_weight` 3 reduce los falsos positivos.
- El volteo aporta poco pero de forma consistente.
- Los canales de realce vascular (Frangi) **no mejoran** la media y aumentan la varianza. Es un indicio débil contra H2 en su versión ingenua, que sería un "prior" vascular hecho a mano.
- **Ensamble** (`code/ensemble_val.py`): los 4 modelos flip y flip_ch3 con TTA, umbral 0.3 y área 200 (elegidos en val) dan 0.645 en val.
- **Test** (segundo uso, `code/eval_test_e1b.py`):
  - Ensamble: **F1 píxel 0.642**, F1 lesión 0.790.
  - Modelos individuales: entre 0.613 y 0.629.
  - El ensamble **supera a Iman et al. 2026 (0.615)**.

## E2 — Comparación de arquitecturas modernas (2026-11-01 y 02)

**Objetivo:** responder si una arquitectura más moderna supera a la U-Net ResNet34 bajo el mismo protocolo y presupuesto.

**Modelos** (15 en total):
- Pipeline propio (`train.py`):
  - U-Net con encoders ResNet34, ConvNeXt-T, EfficientNet-B4 y B5.
  - SegFormer MiT-B2 y B3.
  - Swin-UNETR (MONAI) y MedNeXt-B (MONAI).
  - Modelos de la literatura vascular: DSCNet (ICCV 2023), FR-UNet y CS²-Net, vendorizados en `code/vendor_*.py` con su licencia MIT.
- Pipeline nnU-Net (`nnunet_run.py`): nnU-Net v2 con planes por defecto y con ResEnc-M, U-Mamba Bot y U-Mamba Enc.

**Ejecución:**
1. **Prueba de humo** de 1 época con todos los modelos (`kaggle/configs/e2_smoke.json`, 3.0 h). Sirvió para medir el tiempo por época, detectar errores y fijar el presupuesto.
2. **Presupuesto igualado** de 60 000 muestras por modelo; ver `02_protocolo.md` §3.
3. **Tres kernels de Kaggle** (`kaggle/kernel_e2.py`, lanzados con `kaggle/push_e2.sh`):

| Kernel | Configuración | Duración | Estado |
|---|---|---|---|
| `paper03-e2-smp` | `e2_smp.json` (11 modelos) | 7.2 h | ok |
| `paper03-e2-nnunet` | `e2_nnunet_umamba.json` | ≈3.2 h | nnU-Net ok, U-Mamba falló (ver problemas) |
| `paper03-e2-umamba` | `e2_umamba.json` (con prueba corta previa) | 3.0 h | ok |

**Resultados en val:**
- Los mejores modelos individuales fueron EfficientNet-B5 (0.639) y SegFormer-B2 (0.638), frente a 0.626 de la R34.
- nnU-Net sacó 0.613 y U-Mamba Bot 0.616.

**Ensamble elegido en val** (`code/ensemble_e2.py val`):
- SegFormer-B2 + EfficientNet-B5 + MedNeXt-B, con TTA, umbral 0.35 y área 200.
- Rinde 0.666 en val.

**Test** (tercer y cuarto uso, `code/ensemble_e2.py test`):
- Ensamble: **F1 píxel 0.648**, F1 lesión 0.806 y recall de lesiones pequeñas 0.825. Es el mejor resultado hasta ahora.
- Mejores modelos individuales: SegFormer-B3 (0.637) y U-Net R34 (0.633).
- U-Mamba Bot sacó 0.611 y nnU-Net 0.622.

**Conclusiones de E2:**
1. Con presupuesto igual, **ninguna arquitectura moderna supera con claridad a la U-Net ResNet34**. Las diferencias de 1 a 2 puntos están dentro del ruido entre semillas (hasta ±0.018 en E1b).
2. **El ranking en val no se mantiene en test.** EfficientNet-B5 baja del 1.º al 7.º puesto y SegFormer-B3 sube del 7.º al 1.º. Con val de 192 imágenes y una semilla, la selección entre arquitecturas es ruidosa.
3. **U-Mamba no reproduce el 0.688 publicado** (Rostami et al., 2024) bajo nuestro protocolo: Bot saca 0.611 y Enc 0.548. La brecha parece deberse al protocolo (5 folds sobre train + val, entrenamiento largo, quizá ensamble de folds) más que a la arquitectura.
4. Los modelos diseñados para vasos (DSCNet, FR-UNet) tienen el **mayor recall** de lesiones (0.93 y 0.89 en test), pero muchísimos falsos positivos. Esto encaja con usar la información vascular como guía y no como segmentador directo.
5. Ensamblar arquitecturas distintas aporta de forma consistente: unos +1.1 puntos sobre el mejor modelo individual.

---

## Problemas encontrados y soluciones

| Problema | Causa | Solución |
|---|---|---|
| La pérdida de CS²-Net daba NaN | La atención de afinidad desborda en fp16 | La atención se calcula en fp32 (`vendor_csnet.py`) |
| SwinUNETR y DSCNet no importaban | Faltaba `einops` | Se instala en local y en el kernel |
| El trainer de nnU-Net se escribía en cp1252 | Codificación por defecto de Windows | Se escribe con `encoding="utf-8"` |
| U-Mamba no encontraba sus clases (`fingerprint_extractor_class None`) | La instalación en modo editable deja `nnunetv2.__file__ = None` | Instalación normal (sin `-e`) y búsqueda vía `nnunetv2.__path__[0]` |
| Evaluación muy lenta (27 min por época en CS²-Net) | Correspondencia por lesión O(componentes × lesiones), con ~12k–17k componentes basura | Correspondencia vectorizada por tabla de contingencia: de 365 s a 0.57 s, con resultados idénticos |
| Compilar mamba-ssm tarda ~1 h de GPU | Compilación CUDA en cada sesión | Las ruedas se guardan en un dataset privado (`fraydermm/paper03-wheels`) y se reutilizan |
| U-Mamba fallaba al entrenar: `LRScheduler.__init__() takes from 2 to 3 positional arguments` | El fork (nnU-Net 2.1.1) pasa `verbose` como argumento posicional, y torch 2.11 lo eliminó | Se parchea `polylr.py` en el kernel y se añade una **prueba corta obligatoria** (1 época × 5 iteraciones) antes de las corridas largas |
| La prueba de humo no detectó el error anterior | U-Mamba falló antes, en la instalación | La prueba corta ahora forma parte del propio kernel de U-Mamba |
| Kaggle no muestra el log mientras el kernel corre | Limitación de la API | Se monitorea el estado con `kaggle kernels status` y se descarga el log al terminar |

## Uso de recursos de Kaggle (semana del 2026-11-01)

| Sesión | Horas |
|---|---|
| E1b | 2.9 |
| Prueba de humo E2 | 3.0 |
| E2 nnU-Net | ≈3.2 |
| E2 smp | 7.2 |
| E2 U-Mamba | 3.0 |
| **Total** | **≈19.3 h** de ~30 h semanales |

La cuota exacta hay que confirmarla en la página de Kaggle, que puede contar las sesiones con 2 GPU de otra forma.

## Pendiente

1. **Robustez:** 2–3 semillas de los mejores modelos (SegFormer-B2/B3, R34, ConvNeXt-T), porque el ranking actual tiene ruido.
2. **E4 propuesto:** entrenar con train + val (1200 imágenes) y 150 épocas los modelos más estables, con el ensamble y el umbral fijados de antemano. Así nos acercamos al protocolo de Rostami et al.
3. **Estadística:** intervalos de confianza por bootstrap en test y comparaciones pareadas (ver la propuesta, §9).
4. **E3/MRVG:** modelo vascular entrenado en `syntax` como guía. Se pueden usar los pares emparejados como oráculo.
5. **Pérdidas alternativas y hard mining** (E3–E4 de la propuesta).

---

## E3a (2026-12-02/03): CV agrupado sobre train+val limpio

- Kernel `paper03-e3a`: 15 corridas, 9.2 h en 2×T4. SegFormer-B3 y U-Net R34 (120 épocas, 5 folds agrupados por secuencia, 1194 imágenes) y control R34 con las etiquetas originales. Código: `make_folds.py`, `apply_clean.py`, `train.py --folds`, `ensemble_e3.py`.
- Selección en OOF (etiquetas originales): segb3 px 0.634 / lesión 0.782; r34 0.625 / 0.772; **segb3+r34 (umbral 0.35, área 400) 0.648 / 0.797** → elegido.
- Efecto de la limpieza (r34, OOF, post fijo): px 0.6252 frente a 0.6245, lesión 0.770 frente a 0.763. **Despreciable**, como se esperaba con 9 máscaras cambiadas.
- Post-proceso alternativo (histéresis, umbral relativo) probado en val con el ensamble E2: ninguno mejora; se mantiene umbral + área.
- **TEST (5.º uso, registrado):** px F1 **0.669** (IC 95 % 0.648–0.688), F1 medio/img **0.658** (0.637–0.679), lesión F1 **0.843**, recall de lesión 0.939, recall de pequeñas 0.842, FP/img 0.37, IoU 0.502.
- Frente al ensamble E2 (0.648 / 0.640 / 0.806 / FP 0.49), con bootstrap pareado: **+2.1 pts de px F1 (IC 0.9–3.3; p ≈ 0.0005)** y +1.9 pts de F1 medio/img (IC 0.7–3.2).
- Lectura: con la misma familia de arquitecturas, cambiar el protocolo (más datos, entrenamiento más largo, ensamble de folds) aporta más que cambiar de arquitectura (E2: menos de 1 pt entre las mejores). La brecha con Rostami (0.688) baja a 1.9 pts y queda dentro de nuestro IC.

## E3b (lanzado 2026-12-03): pseudoetiquetas sobre las imágenes de `syntax`

- `code/make_pseudo.py`: de 1200 imágenes de syntax train+val se descartan 482 casi duplicadas (pHash ≤ 10) de cualquier imagen de stenosis, test incluido; syntax/test no se usa. Quedan 718 candidatas.
- Profesor por fold: modelos E3a del fold k (SegFormer-B3 + R34, TTA, umbral 0.35 y área 400). Se conservan las componentes con probabilidad máxima ≥ 0.6 y solo las imágenes en las que los dos modelos coinciden (Dice ≥ 0.5). Resultado: ~290–316 imágenes y ~370–390 lesiones por fold (+31 % de datos).
- Kernel `paper03-e3b`: 10 corridas (segb3 y r34 × 5 folds). Mismos hiperparámetros que E3a y mismo presupuesto de muestras (114 600, ~90 épocas). `folds.json` actual (1192 imágenes, ya sin 481 ni 110). En Kaggle se verifica el md5 de las imágenes de syntax.
- **Regla fijada antes de ver resultados** (`code/ensemble_e3b.py`): E3b frente a E3a se decide en OOF, sobre las mismas 1192 imágenes y con bootstrap pareado. El test solo se usa si E3b gana en OOF.
- Arreglo: `push_e2.sh` crea la carpeta temporal que necesita el CLI de Kaggle en Windows.

### E3b: resultados (2026-12-04)

- **OOF (1192 imágenes, etiquetas originales):** el ensamble segb3+r34 (umbral 0.30, área 400) obtiene px 0.6488 / lesión 0.801 / FP 0.285, frente a 0.6481 / 0.798 / 0.291 de E3a. Cada arquitectura sola: 0.632 / 0.786.
- **Bootstrap pareado OOF (E3b − E3a):** px F1 IC 95 % [−0.51, +0.69] pts; F1 medio/img [−0.25, +1.17]. **Diferencia no significativa.**
- E3b "gana" según la regla (px + lesión), así que se evaluó en test una vez. Es el **6.º uso**, registrado en `test_usage_log.md`.
- **TEST:** px F1 **0.662** (IC 0.640–0.682), F1 medio/img 0.651 (0.630–0.671), lesión F1 0.827, recall de lesión 0.929, recall de pequeñas 0.789, FP/img 0.40.
- **Bootstrap pareado en test (E3b − E3a):** px F1 [−1.31, −0.13] pts; F1 medio/img [−1.41, −0.17]. E3b queda ligeramente **por debajo** de E3a en test.
- Lectura: las pseudoetiquetas de syntax (+31 % de imágenes) no mejoran. En OOF hay un empate y en test una pérdida de 0.7 pts. Es un resultado negativo reportable, coherente con la tesis de que el techo lo fija la anotación (extensión de lesión, conflictos) y no la cantidad de datos o la arquitectura.
- Pendiente de decidir: qué modelo se reporta como final, E3a o E3b. El test no debe ser el criterio. Ver la nota en la conversación del 2026-12-04.
- Arreglo: `ensemble_e3b.py` falla al imprimir "−" en la consola cp1252 de Windows. Se ejecuta con `PYTHONIOENCODING=utf-8`.
