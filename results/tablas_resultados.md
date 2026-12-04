# Tablas de resultados (generadas por code/make_tables.py)


Métricas: F1 píxel = micro sobre todos los píxeles del split; F1 medio/img = macro por imagen; lesión = componentes conexas (conectividad 8) con IoU ≥ 0.1; FP/img = componentes predichas sin lesión asociada por imagen. Recall peq. = tercil inferior de área de lesión (cortes calculados en train).


## E1 — U-Net desde cero, efecto de la resolución (50 épocas, WCE+Dice, pos_weight 10)

### Val limpia (n=192), media de semillas, umbral 0.5

| Modelo | F1 píxel | IoU | F1 medio/img | F1 lesión | Recall lesión | Recall peq. | FP/img | DE F1 píxel |
|---|---|---|---|---|---|---|---|---|
| U-Net desde cero 128 px (n=3) | 0.556 | 0.386 | 0.507 | 0.619 | 0.689 | 0.498 | 1.01 | ±0.008 |
| U-Net desde cero 256 px (n=3) | 0.592 | 0.420 | 0.543 | 0.676 | 0.747 | 0.579 | 0.87 | ±0.001 |
| U-Net desde cero 512 px (n=3) | 0.587 | 0.416 | 0.550 | 0.623 | 0.780 | 0.623 | 1.37 | ±0.002 |

### Test (n=300), media de semillas, umbral 0.5

| Modelo | F1 píxel | IoU | F1 medio/img | F1 lesión | Recall lesión | Recall peq. | FP/img | DE F1 píxel |
|---|---|---|---|---|---|---|---|---|
| U-Net desde cero 128 px (n=3) | 0.572 | 0.400 | 0.539 | 0.624 | 0.868 | 0.690 | 1.16 | ±0.006 |
| U-Net desde cero 256 px (n=3) | 0.584 | 0.412 | 0.548 | 0.628 | 0.875 | 0.708 | 1.16 | ±0.005 |
| U-Net desde cero 512 px (n=3) | 0.581 | 0.410 | 0.553 | 0.562 | 0.894 | 0.760 | 1.63 | ±0.005 |

## E1b — U-Net ResNet34 preentrenada + EMA, 512 px, 100 épocas (cadena de mejoras)

### Val limpia, con post-proceso fijo (umbral 0.4, área 300), media de 2 semillas

| Configuración | F1 píxel | IoU | F1 medio/img | F1 lesión | Recall lesión | Recall peq. | FP/img | DE F1 píxel |
|---|---|---|---|---|---|---|---|---|
| E1b_r34_pw3_flip_ch3 (n=2) | 0.623 | 0.453 | 0.585 | 0.776 | 0.728 | 0.562 | 0.28 | ±0.012 |
| E1b_r34_pw3_flip (n=2) | 0.623 | 0.452 | 0.587 | 0.774 | 0.728 | 0.562 | 0.29 | ±0.003 |
| E1b_r34_pw3 (n=2) | 0.617 | 0.446 | 0.574 | 0.769 | 0.721 | 0.572 | 0.29 | ±0.003 |
| E1b_r34 (n=2) | 0.618 | 0.448 | 0.580 | 0.765 | 0.725 | 0.549 | 0.32 | ±0.008 |

### Ensambles en val (selección de umbral × área)

| Ensamble | F1 píxel | IoU | F1 medio/img | F1 lesión | Recall lesión | Recall peq. | FP/img | Umbral, área |
|---|---|---|---|---|---|---|---|---|
| flip (2) · TTA=no | 0.637 | 0.467 | 0.610 | 0.794 | 0.757 | 0.586 | 0.28 | (0.4, 400) |
| flip_ch3 (2) · TTA=no | 0.632 | 0.462 | 0.599 | 0.798 | 0.776 | 0.638 | 0.32 | (0.3, 400) |
| flip + flip_ch3 (4) · TTA=no | 0.644 | 0.474 | 0.606 | 0.801 | 0.762 | 0.612 | 0.27 | (0.3, 400) |
| flip (2) · TTA=sí | 0.641 | 0.471 | 0.612 | 0.796 | 0.760 | 0.586 | 0.28 | (0.3, 300) |
| flip_ch3 (2) · TTA=sí | 0.643 | 0.474 | 0.606 | 0.799 | 0.771 | 0.612 | 0.30 | (0.3, 300) |
| flip + flip_ch3 (4) · TTA=sí | 0.645 | 0.476 | 0.613 | 0.803 | 0.793 | 0.645 | 0.34 | (0.3, 200) |

### Test (n=300), modelos con post-proceso fijo y ensamble elegido en val

| Modelo | F1 píxel | IoU | F1 medio/img | F1 lesión | Recall lesión | Recall peq. | FP/img |
|---|---|---|---|---|---|---|---|
| E1b_r34_pw3_flip_r512_s0 | 0.629 | 0.458 | 0.620 | 0.806 | 0.900 | 0.825 | 0.42 |
| E1b_r34_pw3_flip_r512_s1 | 0.624 | 0.453 | 0.610 | 0.795 | 0.897 | 0.754 | 0.46 |
| E1b_r34_pw3_flip_ch3_r512_s0 | 0.619 | 0.448 | 0.604 | 0.795 | 0.913 | 0.825 | 0.49 |
| E1b_r34_pw3_flip_ch3_r512_s1 | 0.613 | 0.442 | 0.592 | 0.793 | 0.895 | 0.754 | 0.46 |
| Ensamble 4 modelos + TTA (umbral 0.3, área 200) | 0.642 | 0.472 | 0.632 | 0.790 | 0.939 | 0.877 | 0.56 |

## E2 — Comparación de arquitecturas con presupuesto igual (60 000 muestras, 1 semilla)

Pipeline propio: 60 épocas, pos_weight 3, volteo horizontal, EMA, lr 5e-4. nnU-Net/U-Mamba: 20 épocas de nnU-Net (250 iteraciones × batch 12). Post-proceso fijo (umbral 0.4, área 300) para todos.

### Val limpia (n=192)

| Modelo | F1 píxel | IoU | F1 medio/img | F1 lesión | Recall lesión | Recall peq. | FP/img | Épocas | Min. entren. (T4) | Parámetros |
|---|---|---|---|---|---|---|---|---|---|---|
| U-Net EfficientNet-B5 | 0.639 | 0.469 | 0.604 | 0.785 | 0.743 | 0.559 | 0.28 | 60 | 61 | 31.2M |
| SegFormer MiT-B2 | 0.638 | 0.469 | 0.607 | 0.804 | 0.751 | 0.605 | 0.22 | 60 | 42 | 24.7M |
| U-Net ResNet34 | 0.626 | 0.456 | 0.596 | 0.781 | 0.735 | 0.586 | 0.28 | 60 | 26 | 24.4M |
| U-Net EfficientNet-B4 | 0.624 | 0.453 | 0.599 | 0.772 | 0.729 | 0.566 | 0.30 | 60 | 48 | 20.2M |
| U-Net ConvNeXt-T | 0.622 | 0.452 | 0.598 | 0.760 | 0.702 | 0.513 | 0.27 | 60 | 40 | 31.9M |
| MedNeXt-B | 0.621 | 0.451 | 0.599 | 0.789 | 0.787 | 0.625 | 0.39 | 60 | 189 | 10.4M |
| SegFormer MiT-B3 | 0.621 | 0.450 | 0.594 | 0.771 | 0.715 | 0.539 | 0.27 | 60 | 59 | 44.6M |
| U-Mamba Bot | 0.616 | 0.445 | 0.567 | 0.773 | 0.704 | 0.507 | 0.22 | 20 | 132 | — |
| nnU-Net v2 (planes por defecto) | 0.613 | 0.442 | 0.570 | 0.771 | 0.738 | 0.566 | 0.33 | 20 | 60 | — |
| nnU-Net v2 ResEnc-M | 0.591 | 0.419 | 0.522 | 0.750 | 0.663 | 0.461 | 0.20 | 20 | 115 | — |
| CS²-Net | 0.567 | 0.395 | 0.543 | 0.724 | 0.724 | 0.566 | 0.52 | 60 | 43 | 8.9M |
| Swin-UNETR | 0.562 | 0.390 | 0.538 | 0.725 | 0.740 | 0.592 | 0.57 | 60 | 190 | 25.1M |
| DSCNet | 0.544 | 0.373 | 0.531 | 0.706 | 0.865 | 0.757 | 1.10 | 60 | 95 | 2.1M |
| U-Mamba Enc | 0.539 | 0.369 | 0.487 | 0.685 | 0.616 | 0.428 | 0.34 | 20 | 162 | — |
| FR-UNet | 0.443 | 0.284 | 0.415 | 0.515 | 0.820 | 0.737 | 2.57 | 60 | 44 | 7.4M |

### Ensambles en val (con TTA; selección de umbral × área)

| Ensamble | F1 píxel | IoU | F1 medio/img | F1 lesión | Recall lesión | Recall peq. | FP/img | Umbral, área |
|---|---|---|---|---|---|---|---|---|
| segb2+effb5 | 0.661 | 0.493 | 0.632 | 0.811 | 0.798 | 0.632 | 0.32 | (0.3, 200) |
| segb2+effb5+r34 | 0.661 | 0.493 | 0.633 | 0.814 | 0.796 | 0.625 | 0.30 | (0.3, 300) |
| segb2+effb5+mednext | 0.666 | 0.500 | 0.640 | 0.830 | 0.809 | 0.651 | 0.27 | (0.35, 200) |
| top5 E2 | 0.668 | 0.502 | 0.639 | 0.824 | 0.773 | 0.605 | 0.20 | (0.4, 400) |
| segb2+effb5+E1b(4) | 0.661 | 0.493 | 0.630 | 0.804 | 0.793 | 0.618 | 0.34 | (0.3, 200) |

Elegido para test: **segb2+effb5+mednext**

### Test (n=300)

| Modelo | F1 píxel | IoU | F1 medio/img | F1 lesión | Recall lesión | Recall peq. | FP/img | F1 píxel en val |
|---|---|---|---|---|---|---|---|---|
| SegFormer MiT-B3 | 0.637 | 0.468 | 0.628 | 0.821 | 0.900 | 0.737 | 0.37 | 0.621 |
| U-Net ResNet34 | 0.633 | 0.463 | 0.623 | 0.814 | 0.892 | 0.772 | 0.38 | 0.626 |
| U-Net ConvNeXt-T | 0.627 | 0.457 | 0.607 | 0.797 | 0.884 | 0.702 | 0.42 | 0.622 |
| SegFormer MiT-B2 | 0.627 | 0.457 | 0.621 | 0.822 | 0.903 | 0.702 | 0.37 | 0.638 |
| nnU-Net v2 (planes por defecto) | 0.622 | 0.451 | 0.583 | 0.774 | 0.858 | 0.614 | 0.45 | 0.613 |
| U-Mamba Bot | 0.611 | 0.440 | 0.576 | 0.788 | 0.868 | 0.702 | 0.43 | 0.616 |
| U-Net EfficientNet-B5 | 0.611 | 0.440 | 0.609 | 0.792 | 0.895 | 0.807 | 0.46 | 0.639 |
| U-Net EfficientNet-B4 | 0.603 | 0.432 | 0.600 | 0.772 | 0.889 | 0.754 | 0.53 | 0.624 |
| MedNeXt-B | 0.601 | 0.430 | 0.587 | 0.764 | 0.903 | 0.825 | 0.58 | 0.621 |
| nnU-Net v2 ResEnc-M | 0.595 | 0.423 | 0.550 | 0.765 | 0.800 | 0.544 | 0.37 | 0.591 |
| Swin-UNETR | 0.571 | 0.399 | 0.561 | 0.703 | 0.892 | 0.754 | 0.82 | 0.562 |
| CS²-Net | 0.561 | 0.390 | 0.549 | 0.715 | 0.861 | 0.667 | 0.69 | 0.567 |
| U-Mamba Enc | 0.548 | 0.377 | 0.503 | 0.724 | 0.782 | 0.509 | 0.48 | 0.539 |
| DSCNet | 0.507 | 0.340 | 0.489 | 0.577 | 0.926 | 0.825 | 1.63 | 0.544 |
| FR-UNet | 0.425 | 0.270 | 0.400 | 0.432 | 0.892 | 0.754 | 2.83 | 0.443 |

### Ensamble final en test

| Ensamble | F1 píxel | IoU | F1 medio/img | F1 lesión | Recall lesión | Recall peq. | FP/img | Umbral, área |
|---|---|---|---|---|---|---|---|---|
| ensemble segb2+effb5+mednext | 0.648 | 0.479 | 0.640 | 0.806 | 0.937 | 0.825 | 0.49 | (0.35, 200) |
