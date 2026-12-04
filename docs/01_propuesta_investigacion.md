# Idea de investigación: Segmentación de estenosis coronaria guiada por anatomía vascular y análisis multirresolución

> **Estado:** Propuesta de investigación por validar. Las mejoras descritas son hipótesis metodológicas, no resultados obtenidos.
>
> **Nombre provisional del método:** *Multi-Resolution Vessel-Guided Stenosis Segmentation* (**MRVG-Stenosis**).

## 1. Título tentativo

**Español:** Segmentación automática de estenosis coronaria mediante aprendizaje profundo multirresolución guiado por la anatomía vascular en imágenes angiográficas.

**Inglés:** *Multi-Resolution Vessel-Guided Deep Learning for Coronary Artery Stenosis Segmentation in X-Ray Angiography*.

## 2. Área y problema de investigación

- **Área:** Inteligencia artificial aplicada a imágenes médicas, visión por computador y aprendizaje profundo.
- **Modalidad de imagen:** Angiografía coronaria por rayos X (XCA).
- **Tarea principal:** Segmentación de regiones de estenosis coronaria a nivel de píxel.
- **Problema:** Las regiones de estenosis suelen ser pequeñas frente al fondo de la angiografía; presentan bajo contraste, oclusiones, artefactos y variaciones de anatomía y adquisición. Estos factores dificultan detectar lesiones sin producir falsos positivos.

La propuesta plantea integrar explícitamente información sobre la estructura arterial, conservar los detalles finos mediante procesamiento multirresolución y emplear un entrenamiento enfocado en lesiones difíciles.

## 3. Antecedente principal que se busca mejorar

**Artículo:** Iman et al. (2026), *Coronary artery stenosis segmentation using U-Net architecture with customised loss function*. *Scientific Reports*.

- **DOI:** https://doi.org/10.1038/s41598-026-57585-0
- **Dataset utilizado:** ARCADE.
- **Modelos comparados:** U-Net, SE U-Net y Dense U-Net.
- **Preprocesamiento:** conversión de anotaciones COCO a máscaras binarias, redimensionamiento a **128 × 128**, normalización y aumento de datos.
- **Pérdida personalizada:** combinación de entropía cruzada ponderada y Dice Loss.
- **Mejor resultado reportado en la Tabla 6:** U-Net, **F1 = 0,6147**, precisión **0,5985**, recall **0,6319**, IoU **0,4438**.

**Precaución de reproducibilidad:** El resumen y algunas descripciones del artículo no identifican de modo completamente consistente qué variante obtuvo el mejor resultado. Además, el artículo de Iman et al. describe una partición que difiere de la publicación original del dataset. Se deberá verificar la versión de los archivos y reproducir exactamente el protocolo de evaluación antes de comparar resultados.

### Limitaciones que motivan la investigación

1. La reducción de **512 × 512** (resolución descrita para ARCADE) a **128 × 128** puede eliminar detalles de lesiones pequeñas.
2. La segmentación directa de toda la imagen no incorpora necesariamente una guía anatómica vascular explícita.
3. Ampliar las 1.000 imágenes de entrenamiento mediante aumentos no equivale a disponer de nuevos pacientes o lesiones independientes.
4. Las funciones de pérdida convencionales pueden optimizar solapamiento general sin resolver adecuadamente los límites y el recall de lesiones pequeñas.
5. Es necesario distinguir los resultados de segmentación por píxel de la detección de lesiones por instancia, así como cuantificar la incertidumbre experimental.

## 4. Base de datos

### ARCADE — *Automatic Region-based Coronary Artery Disease Diagnostics using X-ray angiography imagEs*

- **Repositorio oficial:** https://zenodo.org/records/10390295
- **DOI del dataset:** https://doi.org/10.5281/zenodo.10390295
- **Descarga del ZIP COCO:** https://zenodo.org/records/10390295/files/arcade.zip?download=1
- **Archivo:** `arcade.zip` (aproximadamente **451,6 MB**, según la página consultada).
- **Publicación descriptiva:** Popov et al. (2024), *Dataset for Automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray Angiography Images*, *Scientific Data*.
- **DOI del descriptor:** https://doi.org/10.1038/s41597-023-02871-z
- **Código y utilidades oficiales:** https://github.com/cmctec/ARCADE

### Organización de los datos

ARCADE incluye **3.000 imágenes de 512 × 512 píxeles** distribuidas en **dos tareas distintas**, de 1.500 imágenes cada una:

| Subconjunto | Objetivo | Uso en nuestra propuesta |
|---|---|---|
| `syntax/` | Segmentación y clasificación de segmentos arteriales coronarios | Aprender una representación de la anatomía vascular |
| `stenosis/` | Anotaciones de regiones de estenosis | Entrenar y evaluar la segmentación de lesiones |

Las imágenes se entregan en PNG y las anotaciones en JSON de estilo COCO (polígonos y otros campos de anotación).

**Partición comunicada por el artículo original del dataset:** 1.000 imágenes de entrenamiento, 200 de validación y 300 de prueba **por tarea**. El artículo de referencia de 2026 presenta otra distribución; confirmar la partición efectivamente contenida en el ZIP y no modificar el test para ajustar hiperparámetros.

**Restricción clave:** `syntax` y `stenosis` corresponden a conjuntos distintos de imágenes; **no asumir** que cada angiografía tiene simultáneamente una máscara arterial y una de estenosis. La guía vascular debe generarse mediante un modelo previamente entrenado o por un esquema multitarea adecuado, sin utilizar anotaciones ausentes.

**Otra precaución:** el descriptor indica que pueden existir varios fotogramas procedentes de un mismo paciente; cualquier nueva partición deberá evitar filtración entre entrenamiento y evaluación cuando los identificadores estén disponibles.

## 5. Pregunta de investigación

¿En qué medida una arquitectura de segmentación multirresolución guiada por información vascular, combinada con entrenamiento enfocado en regiones difíciles, mejora la segmentación de estenosis coronaria frente a U-Net y modelos de referencia modernos, bajo el mismo conjunto y protocolo de evaluación?

## 6. Objetivos

### Objetivo general

Desarrollar y evaluar un método de segmentación de estenosis coronaria en angiografías por rayos X que aproveche el contexto anatómico vascular y preserve la información de pequeñas lesiones, comparándolo rigurosamente con métodos de referencia sobre ARCADE.

### Objetivos específicos

1. Reproducir y auditar el preprocesamiento, las particiones y las métricas del trabajo de Iman et al. (2026).
2. Determinar el efecto del tamaño de entrada (128, 256 y 512 píxeles) sobre la detección y segmentación de lesiones pequeñas.
3. Entrenar un modelo de representación/segmentación vascular utilizando el subconjunto `syntax`.
4. Integrar una guía vascular **predicha** con una red de segmentación de estenosis que utilice información multiescala.
5. Comparar funciones de pérdida sensibles al desbalance, los límites y las regiones difíciles.
6. Realizar un estudio de ablación, evaluación por lesión, análisis de errores y validación estadística.

## 7. Hipótesis

**H1.** Mantener información a 512 × 512 o utilizar recortes de alta resolución mejora la segmentación de lesiones pequeñas en comparación con el redimensionamiento exclusivo a 128 × 128.

**H2.** Incorporar mapas vasculares **predichos** aporta contexto anatómico útil y reduce falsos positivos frente a un modelo que procesa solo la imagen original.

**H3.** El muestreo de ejemplos difíciles y las pérdidas adaptadas a regiones pequeñas mejoran el equilibrio entre precisión y sensibilidad.

Estas hipótesis se aceptarán o rechazarán según experimentos controlados; **no se presupone** una mejora de F1 determinada.

## 8. Metodología propuesta

### Fase 0. Auditoría del dataset y protocolo

- Descargar `arcade.zip` desde Zenodo y registrar versión y checksum.
- Comprobar el número de imágenes por tarea/partición, integridad de JSON, máscaras vacías, distribución de áreas de lesión y posibles duplicados o imágenes muy similares.
- Definir con precisión la evaluación: F1/Dice por píxel, agregación por imagen y métricas de instancia; documentar la correspondencia con el protocolo oficial ARCADE.
- Reservar el conjunto de prueba para la evaluación final.

### Fase 1. Reproducción del modelo base

- Reproducir U-Net a 128 × 128 con la pérdida Weighted Cross-Entropy + Dice.
- Implementar la misma conversión de anotaciones y un esquema comparable de aumento de datos.
- Registrar semillas, dependencias, parámetros, hardware y tiempo de entrenamiento.
- Considerar **0,6147 F1** solo como resultado **publicado**, no como resultado propio o comparación válida hasta demostrar equivalencia del protocolo.

### Fase 2. Baselines modernos y resolución

- Evaluar U-Net a **128, 256 y 512** con cambios controlados.
- Entrenar **nnU-Net v2** como baseline moderno.
- Comparar imágenes originales con técnicas opcionales de realce (CLAHE, white top-hat) en un experimento independiente; no dar por hecho que realzar contraste siempre ayuda.
- Utilizar transformaciones de aumento clínicamente razonables, aplicadas de forma idéntica a imagen y máscara.

### Fase 3. Aprendizaje de contexto vascular

- Entrenar una red con la tarea `syntax` para producir un **mapa probabilístico de vasos**.
- Probar un baseline simple (por ejemplo, nnU-Net v2) para segmentación vascular.
- Evitar penalizar automáticamente todas las ramas no anotadas como fondo verdadero: el artículo descriptivo de ARCADE advierte que las anotaciones vasculares pueden ser incompletas.
- Generar predicciones para el subconjunto `stenosis`; **no usar máscaras de vasos supuestamente emparejadas que ARCADE no proporciona**.
- Evitar cualquier paso que introduzca información desde imágenes de prueba durante el entrenamiento o selección de modelos.

### Fase 4. Arquitectura propuesta: MRVG-Stenosis

```text
Imagen XCA (512 × 512)
          │
          ├─────────────────────────────────┐
          │                                 │
          ▼                                 ▼
Modelo vascular entrenado             Encoder multiescala
con la tarea syntax                   sobre imagen original
          │                                 │
          ▼                                 │
Mapa vascular predicho ────────────────┤
          │                                 │
          └───────── Fusión anatómica ──────┘
                           │
                           ▼
               Predicción inicial de estenosis
                           │
                           ▼
            Propuestas de regiones candidatas
                           │
                           ▼
             Refinamiento a alta resolución
                           │
                           ▼
                  Máscara final de lesión
```

**Diseño de seguridad experimental:** las regiones candidatas en inferencia deben obtenerse de **predicciones**, nunca de máscaras reales de lesiones. Mantener una vía global o una estrategia de propuestas con suficiente recall para que un error en la detección vascular no descarte sistemáticamente estenosis verdaderas.

### Fase 5. Funciones de pérdida y muestreo

Comparar, de manera controlada:

1. **Weighted Cross-Entropy + Dice** (pérdida del artículo de referencia).
2. **Focal Tversky + Dice**.
3. **Focal Tversky + Dice + Boundary Loss**, si la implementación y las anotaciones lo permiten.
4. Muestreo convencional frente a muestreo de parches que incluya lesiones pequeñas y **hard negatives**.

Una pérdida candidata sería:

\[
\mathcal{L} = \lambda_1 \mathcal{L}_{\text{FocalTversky}}
+ \lambda_2 \mathcal{L}_{\text{Dice}}
+ \lambda_3 \mathcal{L}_{\text{Boundary}}
\]

Los coeficientes \(\lambda_1,\lambda_2,\lambda_3\), umbrales de binarización y reglas de selección se ajustarán **solo con el conjunto de validación**.

### Fase 6. Experimentos de ablación

| ID | Modelo / variante | Pregunta evaluada |
|---|---|---|
| E0 | U-Net, 128 × 128 | ¿Se reproduce el baseline publicado? |
| E1 | U-Net, 256 × 256 y 512 × 512 | ¿Cuánto aporta la resolución? |
| E2 | nnU-Net v2 | ¿Qué aporta un baseline autoajustado? |
| E3 | Mejor baseline + nuevas pérdidas | ¿Cuánto aporta el objetivo de entrenamiento? |
| E4 | Mejor baseline + hard example mining | ¿Cuánto aporta el muestreo? |
| E5 | Modelo guiado por mapa vascular predicho | ¿Cuánto aporta la anatomía? |
| E6 | MRVG-Stenosis completo | ¿Cuál es el efecto conjunto? |

Incluir como comparación adicional una implementación disponible de trabajos recientes con guía vascular, de modo que la contribución no sea simplemente repetir atención multiescala o supervisión de la línea central.

## 9. Plan de evaluación

**Métricas principales:**

- Dice / F1 de segmentación (especificando agregación).
- Intersection over Union (IoU).
- Precisión, recall y F1 **por lesión** usando un criterio de correspondencia predefinido.
- Falsos positivos por imagen, especialmente fuera del árbol vascular.
- Rendimiento estratificado por tamaño de lesión, contraste y características observables.

**Rigor estadístico:**

- Múltiples semillas (idealmente cinco por configuración principal).
- Intervalos de confianza mediante bootstrap **a la unidad independiente disponible** (preferentemente paciente; si no se dispone de identificadores, indicar expresamente esa limitación).
- Comparaciones pareadas sobre las mismas imágenes de prueba.
- Reporte del número de parámetros, memoria, tiempo de entrenamiento e inferencia.
- Visualización de verdaderos positivos, falsos positivos, falsos negativos y fallos de la etapa vascular.

**Importante:** comparar solo cifras obtenidas con las mismas particiones, definiciones de métricas y umbrales de evaluación. No equiparar sin más un F1 por píxel con un F1 por detección de objetos.

## 10. Posibles contribuciones científicas

- Evidencia cuantitativa del efecto de conservar alta resolución en la segmentación de estenosis pequeñas.
- Integración de información vascular aprendida desde una **tarea con etiquetas separadas**, sin necesidad de máscaras duales de una misma imagen.
- Un diseño de refinamiento que use contexto global y detalle local para limitar los errores de una segmentación en cascada.
- Un protocolo de evaluación reproducible centrado en lesiones, errores y robustez, además de métricas de píxel.

> **Criterio de novedad:** cada aporte debe contrastarse con trabajos publicados antes de presentar el método como novedoso; la simple combinación de U-Net, atención, multiescala y nuevas pérdidas no basta por sí sola.

## 11. Riesgos y limitaciones

| Riesgo | Mitigación |
|---|---|
| Pocas anotaciones de estenosis | Uso de parches, aumento controlado y regularización |
| Las dos tareas no incluyen máscaras emparejadas | Modelo vascular separado y predicciones auxiliares |
| Anotaciones incompletas de algunas ramas | Considerar regiones inciertas y revisar falsos positivos vasculares |
| Fuga de datos entre fotogramas de un paciente | Verificar metadatos disponibles; evitar particiones aleatorias sin auditoría |
| Pérdida de lesiones si falla la etapa vascular | Conservar vía global y analizar recall de propuestas |
| Diferencias entre métricas publicadas | Reproducir el protocolo oficial y reportar definiciones |
| Recursos limitados en Colab | Entrenamiento por etapas, mixed precision, parches y batches pequeños |
| Posible falta de novedad respecto a trabajos existentes | Revisión focalizada y experimentos de ablación bien controlados |

**Alcance clínico:** las máscaras de ARCADE permiten investigar localización/segmentación de lesiones, pero **no validan por sí solas** una medición automática del porcentaje exacto de estrechamiento ni una decisión terapéutica. Esa ampliación requeriría validación clínica adicional (p. ej., mediciones QCA).

## 12. Herramientas y entorno

- **Python** y **PyTorch**.
- **nnU-Net v2**, **MONAI** (opcional) y **Albumentations**.
- **OpenCV**, NumPy, pandas, Matplotlib, scikit-image.
- **pycocotools** para interpretar anotaciones COCO.
- **Google Colab** o GPU NVIDIA para el entrenamiento inicial.
- Git y archivos de configuración para garantizar experimentos repetibles.

Repositorio nnU-Net v2: https://github.com/MIC-DKFZ/nnUNet

## 13. Plan de ejecución inicial

- [ ] Descargar y descomprimir `arcade.zip`.
- [ ] Confirmar estructura, particiones, cantidad de anotaciones y tamaño real de las imágenes.
- [ ] Visualizar 20–30 pares imagen/máscara y clasificar los errores potenciales de las anotaciones.
- [ ] Convertir anotaciones COCO a máscaras sin perder polígonos ni identificadores.
- [ ] Implementar métricas compatibles con el protocolo oficial.
- [ ] Reproducir la U-Net original a 128 × 128.
- [ ] Experimentar con 256 × 256 y 512 × 512.
- [ ] Entrenar nnU-Net v2 como segundo baseline.
- [ ] Preparar y evaluar el modelo vascular sobre `syntax`.
- [ ] Integrar mapas vasculares predichos con la tarea `stenosis`.
- [ ] Probar pérdidas alternativas y hard example mining.
- [ ] Ejecutar ablaciones, análisis estadístico y evaluación final del test.

## 14. Resultados esperados y criterio de éxito

**Resultado deseado, no garantizado:** superar de manera estadísticamente defendible los baselines reproducidos, especialmente en recall por lesión pequeña, precisión y reducción de falsos positivos.

Un resultado publicable también podría consistir en demostrar con rigor **qué componentes no mejoran** el rendimiento y por qué, siempre que el análisis ofrezca conocimiento generalizable. No se fija un porcentaje de mejora como objetivo obligatorio antes de ejecutar los experimentos.

## 15. Referencias y enlaces

1. Iman, N., et al. (2026). *Coronary artery stenosis segmentation using U-Net architecture with customised loss function*. *Scientific Reports*. https://doi.org/10.1038/s41598-026-57585-0
2. Popov, M., et al. (2024). *Dataset for Automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray Angiography Images*. *Scientific Data, 11*, 20. https://doi.org/10.1038/s41597-023-02871-z
3. ARCADE Dataset (Zenodo): https://zenodo.org/records/10390295
4. Repositorio ARCADE: https://github.com/cmctec/ARCADE
5. nnU-Net v2: https://github.com/MIC-DKFZ/nnUNet

---

**Resumen en una línea:** mejorar la segmentación de pequeñas estenosis coronarias aprovechando contexto vascular aprendido de `syntax`, una rama multirresolución y un refinamiento entrenado con ejemplos difíciles, validado rigurosamente sobre `stenosis`.
