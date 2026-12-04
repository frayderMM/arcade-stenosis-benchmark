# Análisis de errores antes de E3 (2026-12-02)

Script: `code/error_analysis.py` (no usa test). Ensamble E2 elegido (SegFormer-B2 + EfficientNet-B5 + MedNeXt, TTA, umbral 0.35, área 200) y 6 modelos individuales. Salidas en `results/error_analysis/`: CSV por imagen, por lesión y por componente predicha; figuras `val_peores_*.png` y `train_peores_*.png`; pares casi duplicados en `near_dup_label_*`.

## Validación limpia (n = 192)

| Indicador | Valor |
|---|---|
| Dice por imagen: media / mediana | 0.640 / 0.693 |
| Imágenes con Dice ≥ 0.7 / < 0.3 / = 0 | 90 / 15 / 8 |
| Parte de la pérdida total que concentra el 20 % peor de imágenes | 38 % |
| Imágenes donde fallan los 6 modelos (Dice < 0.3) / donde fallan ≥ 4 | 6 / 15 |
| Lesiones perdidas | 69 de 362; recall por tamaño: pequeñas 0.65, medianas 0.88, grandes 0.97 |
| Área mediana: lesiones perdidas / detectadas | 488 / 1095 px |
| Lesiones perdidas con probabilidad máxima > 0.2 | 41 de 69: el modelo las "ve", pero quedan por debajo del umbral |
| Componentes FP / FP con probabilidad > 0.8 | 51 / 26 |

**Tipos de error en las 15 imágenes con Dice < 0.3:**

| Tipo | Imágenes |
|---|---|
| FN + FP: marca otra estenosis del mismo árbol y pierde la anotada | 8 |
| FP: detecta la lesión pero añade FP grandes | 6 |
| FN puro | 1 |
| Solo de contorno | 0 |

**Patrones observados en las figuras:**
1. **La estenosis "equivocada" del mismo vaso.** Muchos FP de alta confianza están sobre estrechamientos plausibles (106, 125, 135, 172, 185, 98). Lo más probable es que haya **estenosis sin anotar o ambiguas**, no ruido del modelo.
2. **Sobreextensión a lo largo del vaso.** En 137, 152, 178, 62 y 134 la predicción cubre un tramo largo del vaso y su área es de 3 a 5 veces la de la anotación: el modelo segmenta "vaso enfermo" en vez del punto focal de la estenosis.
3. **Anotaciones atípicas.** Por ejemplo, 97 tiene una región en "L" de 4836 px que abarca una bifurcación.
4. **No influye** el número de lesiones por imagen (Dice de 0.58 a 0.69 sin tendencia) ni el contraste local de la lesión.

## Train (en muestra, n = 1000)

El ensamble ajusta bien el train (Dice medio 0.85; solo 6 imágenes por debajo de 0.3), así que no hay subajuste. Problemas de anotación confirmados a ojo:
- **train/218**: máscara vacía, pero es la misma imagen que val/58 (pHash 0), que tiene 2243 px de estenosis. **Es una anotación faltante.**
- **train/210 frente a train/286**: misma vista, misma secuencia, y estenosis distintas marcadas en cada fotograma. **Las anotaciones son inconsistentes entre fotogramas.**
- Otros pares de la misma secuencia (423/782, 607/879, 429/698, 438/847, 679/val155) sí son consistentes; su Dice entre máscaras cercano a 0 se debe solo al movimiento cardíaco.

## Implicaciones para E3

1. **Los errores graves son de los datos, no de la arquitectura.** 15 imágenes fallan en 4 o más de los 6 modelos. Probar más arquitecturas (E3d) no los resolverá, así que E3d baja de prioridad. Lo que sí puede ayudar es el contexto (canal vascular), más datos y pseudoetiquetas.
2. **Validación cruzada agrupada.** En el 5-fold sobre train+val, los fotogramas de una misma secuencia (clústeres pHash) tienen que ir **al mismo fold**. Si no, el CV tiene fugas y el umbral se ajusta de forma optimista.
3. **Corregir etiquetas antes de entrenar:** usar la máscara de val/58 para train/218 (o excluirla), y marcar los pares inconsistentes (210/286) para revisión clínica o exclusión.
4. **Post-proceso sin coste de entrenamiento:** umbral con histéresis (semilla alta y crecimiento bajo) y un filtro por forma o longitud de componente. Hay 41 lesiones perdidas con probabilidad > 0.2 y varias predicciones sobreextendidas. Se ajusta con las predicciones fuera de fold.
5. **Pérdida:** probar Tversky o Focal-Tversky con más peso en FP, o un término de frontera, contra la sobreextensión. Hay que medir el efecto en el F1 de lesión.
6. **Para el paper:** sección de límites de la anotación (estenosis sin anotar e inconsistencias entre fotogramas). Esto refuerza la conclusión de que la variabilidad de los datos domina sobre la de la arquitectura.

## Limpieza aplicada (`code/clean_data.py`, 2026-12-02)

Solo se tocan train y val. **El test no se modifica** y siempre se evalúa con las etiquetas originales. La versión limpia queda en `~/paper03_work/data/stenosis_clean/` y se activa con `train.py --clean`. El informe completo, con figuras antes y después, está en `results/data_cleaning/`.

| Corrección | Casos | Detalle |
|---|---|---|
| Imágenes idénticas (md5) con máscaras distintas → unión | 4 pares | 86 = 916, 148 = 799, 545 = 864 (duplicados dentro de train **anotados dos veces de forma distinta**) y 218 = val/58 (máscara vacía en train) |
| Propagación entre fotogramas casi idénticos (pHash ≤ 4, MAD ≤ 10, ECC ≥ 0.97; la lesión debe caer sobre un vaso) | 5 lesiones en 4 imágenes | 126 ← val/180, 210 ← 286, 584 ← 559, 962 ← 797 |
| Exclusiones de train | 5 | 3 copias duplicadas (799, 864, 916) y 2 máscaras vacías sin corrección posible (738, 888) |
| Inconsistencias no corregidas | 41 lesiones | Pares con pHash 6–8: suelen ser falsos pares por los bordes negros o fotogramas con mucho movimiento. Una primera versión con reglas laxas propagaba lesiones a imágenes distintas o duplicaba la misma lesión desplazada, y se descartó tras revisarla visualmente |
| Grupos de secuencia para el CV | 81 grupos de más de una imagen (232 imágenes, el mayor de 24); 23 grupos mezclan train y val | `results/data_cleaning/groups.json` |

Resultado: train limpio con 995 imágenes, 9 máscaras cambiadas en train y 0 en val, +9.4k px de lesión.

**Lo que esta limpieza no puede resolver:** las estenosis plausibles sin anotar, que son los FP de alta confianza (26 en val con probabilidad > 0.8; ver `results/error_analysis/val_pred_components.csv`). Corregirlas requiere revisión clínica; no hay que inventar etiquetas.

## Errores del ensamble E3a (predicciones OOF, n = 1194, 2026-12-03)

Script: `code/error_analysis_e3.py`. Etiquetas de referencia: las originales. Figuras: `results/error_analysis/e3a_oof_peores_*.png` (peores imágenes) y `e3a_extension_peores_*.png` (más sobreextensión e infrasegmentación).

| Indicador | Valor |
|---|---|
| Dice por imagen: media / mediana | 0.611 / 0.667 |
| Imágenes con Dice ≥ 0.7 / < 0.3 / < 0.1 | 520 / 130 / 96 |
| Precisión / recall de píxel (OOF) | 0.646 / 0.649 |
| **Píxeles FP**: por sobreextensión de detecciones correctas / por componentes espurias | **66 %** / 34 % |
| **Píxeles FN**: por infrasegmentación de lesiones detectadas / por lesiones perdidas | **62 %** / 38 % |
| Precisión si no hubiera sobreextensión / si no hubiera componentes espurias | 0.843 / 0.735 |
| Detecciones correctas: razón de área pred/GT (mediana); con razón > 2; con razón < 0.5 | 1.04; 7.7 %; 9.8 % |
| Lesiones perdidas | 415 de 1915; recall: pequeñas 0.62, medianas 0.83, grandes 0.92 |
| Lesiones perdidas en imágenes donde el modelo sí acierta otra lesión sin FP | ~69 % |
| Imágenes con Dice < 0.3: otra estenosis del árbol (FN + FP) / solo FN / solo FP / forma | 85 / 27 / 10 / 8 |
| … de esas 85, con la FP a ≤ 30 px de la lesión perdida (fallo de localización por poco) | 36 (42 %) |
| Peores imágenes de val en E2 que siguen fallando (Dice < 0.4) | 10 de 15 |

**Conclusiones:**
1. **La pérdida de precisión de píxel viene sobre todo de la extensión, no de detecciones falsas.** El modelo cubre tramos largos del vaso cuando hay enfermedad difusa (255, 657, 846, 992, val/54, val/70), donde el anotador marcó estenosis focales separadas. El caso opuesto es igual de frecuente: lesiones anotadas como tramos largos que el modelo cubre solo en parte (544, 994, 474). La anotación no tiene un criterio estable de longitud (focal o difusa), y el modelo aprende un promedio. **Esto limita el techo del F1 de píxel con cualquier arquitectura.**
2. **Una pérdida Tversky que castigue más los FP probablemente no ayude.** Desplazaría el equilibrio precisión/recall, pero el umbral elegido en OOF ya optimiza ese equilibrio, y los FN por infrasegmentación (62 %) son tantos como los FP por sobreextensión. Ganaría en unas imágenes y perdería en otras.
3. **Lesiones múltiples.** La mayoría de las lesiones perdidas son pequeñas y están en imágenes con varias estenosis, donde el modelo acierta la más visible. Es la vía de mejora más clara (pseudoetiquetas, más contexto).
4. **Fallos de localización por poco.** El 42 % de las peores imágenes son una predicción a ≤ 30 px de la lesión, en el mismo vaso. El criterio de lesión (IoU ≥ 0.1) los cuenta como una FN y una FP a la vez. Conviene reportar también una métrica de detección por distancia en material suplementario.
5. **Confirmación de la limpieza.** train/218 (máscara original vacía) recibe en OOF una predicción de estenosis donde val/58 la tiene anotada.

## ¿Imagen difícil o etiqueta dudosa? (OOF de E3a, 2026-12-03)

Script: `code/failure_characteristics.py`. Se comparan 130 imágenes que fallan (Dice < 0.3) con 520 bien predichas (Dice ≥ 0.7). Salidas: `results/error_analysis/caract_*` y la figura `caract_etiqueta_sospechosa_peores_*.png` (en esta figura, los conteos del título son de relleno y no hay que leerlos).

**Capacidad de cada grupo de variables para anticipar el fallo** (AUC con CV de 5 folds; 0.5 = azar):

| Variables | AUC |
|---|---|
| Solo calidad de imagen (brillo, contraste, rango dinámico, ruido, nitidez, bordes, vaso visible) | 0.63 |
| Solo características de la etiqueta (tamaño, forma y contraste de la lesión, polígono sobre vaso, inconsistencias) | 0.81 |
| Solo comportamiento del modelo (confianza fuera de la etiqueta, acuerdo SegFormer/R34) | 0.93 |
| Todas | 0.94 |

**Variables individuales** (Mann-Whitney con corrección de Holm):
- **Calidad de imagen: casi irrelevante.** Las imágenes borrosas, de bajo contraste o con poco rango dinámico fallan a la misma tasa que las demás (~9–10 %). Hay una tendencia leve en las más ruidosas (15 % frente a 9 %) y, al revés de lo esperado, en las de **vasos muy contrastados** (20 % frente a 8–9 %): un árbol muy visible ofrece más estrechamientos candidatos.
- **Tamaño de la lesión: el factor más fuerte de la imagen.** Tasa de fallo por cuartil de área de la lesión más pequeña: 21 % → 11 % → 8 % → 4 %. Mediana del área total: 895 px en las que fallan frente a 1939 px en las que aciertan.
- **Estrechamiento poco visible:** cuanto menor es el contraste local de la lesión, más falla (16 % en el cuartil más bajo frente a 8–10 %).
- **Desacuerdo entre modelos:** cuando SegFormer y R34 no coinciden (acuerdo < 0.5) la imagen falla en el 47 % de los casos, frente al 3 % de las que aciertan (13.6 veces más). Es un buen indicador de incertidumbre.

**Señales de etiqueta dudosa** (frecuencia en las que fallan frente a las que aciertan):

| Señal | Fallan | Aciertan | Razón |
|---|---|---|---|
| Zona etiquetada sin estrechamiento visible (no más oscura que su entorno) | 5 % (7 imágenes) | 0 % | muy específica |
| Lesión pequeña (< 600 px) | 47 % | 15 % | 3.0× |
| Polígono en buena parte fuera del vaso (según Frangi) | 25 % | 13 % | 1.9× |
| Ambos modelos coinciden con alta confianza fuera de la etiqueta | 43 % | 25 % | 1.7× |
| Fotograma con etiquetas inconsistentes en su secuencia | 4 % | 3 % | 1.2× |

**Revisión visual de los casos sospechosos:**
- **Errores de etiquetado claros:**
  - **train/481:** el polígono está sobre un **cable o catéter** (hay un dispositivo implantado en la imagen), no sobre una arteria coronaria.
  - **train/110:** el polígono está **desplazado al lado del vaso**; el modelo marca el vaso.
- **Ambiguos:** 112, 917, 177, 659 y 111. El anotador marcó una rama o un tramo y el modelo otro estrechamiento visible del árbol; no se puede decidir sin un clínico.
- **Fallos de localización por poco o de extensión:** 61, 150, 170, val/25.

**Conclusión:** los fallos **no se explican por la calidad de la imagen**. Se explican por: (1) **lesiones difíciles de verdad**, pequeñas y con estrechamiento sutil; (2) **ambigüedad de la anotación**, con estenosis plausibles sin anotar (los modelos también marcan otras zonas con alta confianza en el 25 % de las imágenes que aciertan, así que no es exclusivo de los fallos) y extensión variable; y (3) **unos pocos errores de etiquetado claros** (481, 110, además de 218 y de los duplicados inconsistentes ya corregidos). Una clasificación heurística imagen por imagen no es fiable: las señales de "imagen difícil" aparecen en el 43 % de las imágenes que aciertan.

## Acciones tomadas (2026-12-03)

1. **Exclusiones manuales** en `clean_data.py` (`MANUAL_EXCLUDE`): train/481 (polígono sobre un cable o catéter) y train/110 (polígono desplazado). `folds.json` queda con 1192 imágenes. Se conserva la asignación de folds de E3a (0 imágenes cambian de fold) y la versión exacta de E3a queda congelada en `folds_e3a.json`, `clean_patch_e3a.npz` y `exclude_e3a.json` (`ensemble_e3.py` usa `folds_e3a.json`).
2. **Paper:** nueva sección 5.5 (dónde fallan los modelos), limitación 8 ampliada y recomendación (7) en la sección 5.7. Queda pendiente integrar E3a en las secciones 3 y 4.
3. **Revisión clínica a ciegas:** `code/make_review_sheet.py` genera `results/revision_clinica/revision_estenosis.html`, con 36 casos:
   - 6 con la zona anotada sin estrechamiento visible;
   - 14 en los que los modelos señalan con alta confianza otra zona;
   - 12 que fallan con todos los modelos;
   - 4 controles.

   La anotación y el modelo se muestran como "Marca A" y "Marca B", en orden aleatorio y equilibrado (18/18). Las respuestas se exportan a CSV. **La clave (`clave_NO_ENVIAR.json`) no se envía al revisor.**
