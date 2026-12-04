# Resultados consolidados

Este documento resume e interpreta los resultados. Las cifras completas, con todas las métricas, están en `results/tablas_resultados.md` (generado por `code/make_tables.py`). La definición de cada métrica está en `02_protocolo.md` §2.

## 1. Mejor resultado por experimento (test oficial, n = 300)

| Experimento | Mejor configuración | F1 píxel | F1 medio/img | F1 lesión | Recall lesión | FP/img |
|---|---|---|---|---|---|---|
| E1 | U-Net desde cero, 256 px (media de 3 semillas) | 0.584 | 0.548 | 0.628 | 0.875 | 1.16 |
| E1b | Ensamble de 4 U-Net R34 + TTA | 0.642 | 0.632 | 0.790 | 0.939 | 0.56 |
| E2 (modelo individual) | SegFormer MiT-B3 | 0.637 | 0.628 | 0.821 | 0.900 | 0.37 |
| **E2 (ensamble)** | **SegFormer-B2 + EfficientNet-B5 + MedNeXt-B + TTA** | **0.648** | **0.640** | **0.806** | **0.937** | 0.49 |

## 2. Comparación con la literatura (test oficial de ARCADE-stenosis)

| Trabajo | Método | F1 | Comparado con nuestro 0.648 | Observaciones |
|---|---|---|---|---|
| Rostami et al. 2024 (arXiv 2412.02568) | U-Mamba Bot, 500M parámetros | 0.688 | −4.0 | 5 folds sobre train + val; no reportan épocas ni definen la agregación del F1 |
| Rostami et al. 2024 | U-Mamba Enc | 0.686 | −3.8 | Igual que la fila anterior |
| Rostami et al. 2024 | Swin-UMamba | 0.668 | −2.0 | Igual que la fila anterior |
| **Este trabajo** | **Ensamble E2** | **0.648** | — | Protocolo limpio, val deduplicada, test usado solo con configuraciones cerradas |
| Iman et al. 2026 (*Sci. Rep.*) | U-Net + WCE/Dice, 128 px | 0.615 | **+3.3** | Su partición difiere de la oficial |
| SSASS (Lee et al. 2023) | Semisupervisado | 0.536–0.570 | ≥ +7.8 | Los valores citados son inconsistentes entre fuentes |
| StenUNet (Lin et al. 2023) | 3.º del challenge ARCADE | 0.535 | +11.3 | — |
| Bilal et al. 2023 | Ensamble, 5.º del challenge | 0.394 | +25.4 | — |

**U-Mamba reentrenado con nuestro protocolo** (presupuesto igualado, 1 semilla) sacó 0.611 en Bot y 0.548 en Enc. Es decir, **0.077 y 0.138 por debajo de lo publicado**, y por debajo de nuestra U-Net R34 (0.633). La ventaja reportada de Mamba no se reproduce bajo un protocolo común.

## 3. Respuesta a las hipótesis (estado actual)

| Hipótesis | Estado | Evidencia |
|---|---|---|
| **H1:** la resolución alta mejora las lesiones pequeñas | **Parcialmente sostenida** | De 128 a 512 px el recall de lesiones pequeñas en test sube de 0.69 a 0.76, pero el F1 píxel se estanca (0.584 a 256 px frente a 0.581 a 512 px) y los FP suben. |
| **H2:** la guía vascular reduce los FP | **Sin evaluar todavía** | El realce vascular hecho a mano (canal Frangi) no ayudó (E1b). Los modelos vasculares (DSCNet, FR-UNet) tienen recall alto pero muchos FP. Falta E3 con un mapa vascular aprendido de `syntax`. |
| **H3:** pérdidas y muestreo de casos difíciles | **Sin evaluar** | Pendiente. |

## 4. Hallazgos que pueden sostener el artículo

1. **Un protocolo limpio cambia las conclusiones.** Bajo presupuesto igual, nnU-Net, U-Mamba, Swin-UNETR, MedNeXt y SegFormer no superan con claridad a una U-Net ResNet34 bien entrenada. La brecha con el estado del arte publicado parece deberse al protocolo de entrenamiento y evaluación, no a la arquitectura.
2. **La selección de modelos en val es poco fiable** con una sola semilla y 192 imágenes: el ranking cambia mucho entre val y test. Esto justifica reportar varias semillas, intervalos de confianza y comparaciones pareadas.
3. **Los ensambles de arquitecturas heterogéneas** aportan una ganancia estable, de +1.1 a +1.5 puntos sobre el mejor modelo individual.
4. **Las métricas por lesión cuentan otra historia que el F1 píxel.** Algunos modelos con F1 píxel similar difieren mucho en FP por imagen (0.37 frente a 0.58) o en recall de lesiones pequeñas.

## 5. Limitaciones declaradas

- Una sola semilla por arquitectura en E2.
- nnU-Net y U-Mamba se entrenaron 20 épocas propias (60 000 muestras), frente a las 1000 habituales.
- DSCNet y FR-UNet se entrenaron con recortes de 256 px por memoria; la inferencia se hizo sobre la imagen completa.
- Hay desplazamiento de distribución entre val y test (ver `02_protocolo.md` §1): las cifras de val sobreestiman o subestiman según la métrica.
- No hay identificadores de paciente, así que el bootstrap solo puede hacerse a nivel de imagen.
