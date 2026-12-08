# Arquitectura y entrenamiento

## 1. Selección de la tarea de visión por computador

Gestify Vision utiliza clasificación multiclase de imágenes para reconocer gestos estáticos de la mano y asociarlos con mensajes de comunicación previamente definidos.

Cada imagen pertenece a una de las 12 categorías seleccionadas: once gestos funcionales y la clase `no_gesture`.

Se selecciona clasificación de imágenes porque el objetivo consiste en identificar el gesto presente en la imagen, sin necesidad de determinar su ubicación mediante cajas delimitadoras ni realizar una segmentación a nivel de píxel.

Esta elección permite reducir la complejidad del sistema y concentrar los recursos computacionales en el reconocimiento del gesto.

## 2. Selección de la arquitectura

Se utiliza MobileNetV2, una red neuronal convolucional diseñada para aplicaciones con recursos computacionales limitados.

Su arquitectura incorpora tres elementos principales:

- **Convoluciones separables en profundidad:** separan el procesamiento espacial de la combinación de canales, reduciendo el número de operaciones respecto a una convolución convencional.
- **Bloques residuales invertidos:** expanden temporalmente la representación de características y posteriormente la proyectan a un espacio de menor dimensión.
- **Cuellos de botella lineales:** utilizan una proyección lineal para reducir la pérdida de información durante la reducción dimensional.

Estas características permiten obtener un modelo ligero, adecuado para la clasificación de gestos y su posterior ejecución en CPU mediante ExecuTorch.

## 3. Comparación de arquitecturas candidatas

Para fundamentar la selección de MobileNetV2, se realiza una comparación documental con otras arquitecturas convolucionales disponibles en torchvision.

| Arquitectura | Pesos preentrenados | Parámetros | Tamaño (MB) | GFLOPS | Top-1 ImageNet (%) |
|---|---|---:|---:|---:|---:|
| **MobileNetV2** | IMAGENET1K_V2 | 3.504.872 | 13,6 | 0,30 | 72,154 |
| MobileNetV3-Small | IMAGENET1K_V1 | 2.542.856 | 9,8 | 0,06 | 67,668 |
| ResNet-18 | IMAGENET1K_V1 | 11.689.512 | 44,7 | 1,81 | 69,758 |
| EfficientNet-B0 | IMAGENET1K_V1 | 5.288.548 | 20,5 | 0,39 | 77,692 |

**Fuente:** documentación oficial de torchvision [1–4].

Los valores corresponden a los modelos originales preentrenados para las 1.000 categorías de ImageNet-1K. El tamaño representa el archivo de pesos reportado por torchvision y no el consumo de memoria RAM durante inferencia.

### Análisis comparativo

- **MobileNetV3-Small:** presenta el menor número de parámetros y costo computacional de las arquitecturas comparadas, aunque registra una menor exactitud Top-1 en ImageNet.
- **ResNet-18:** constituye una arquitectura de referencia basada en conexiones residuales. Sin embargo, posee un mayor número de parámetros y costo computacional.
- **EfficientNet-B0:** obtiene la mayor exactitud Top-1 en ImageNet dentro de esta comparación, a cambio de un mayor número de parámetros y tamaño de archivo respecto a MobileNetV2.
- **MobileNetV2:** ofrece un equilibrio favorable entre capacidad de representación, tamaño y costo computacional.

Respecto a ResNet-18, MobileNetV2 posee aproximadamente un 70 % menos de parámetros y un 83 % menos de costo computacional teórico según los GFLOPS reportados.

La selección de MobileNetV2 responde al objetivo de desarrollar un sistema de clasificación ligero, con buen rendimiento y posibilidad de ejecución en dispositivos con recursos limitados.

La comparación es documental. Las arquitecturas alternativas no fueron entrenadas sobre HaGRID, por lo que no se afirma que MobileNetV2 presente un rendimiento superior a ellas en la clasificación de gestos.

## 4. Transferencia de aprendizaje

Se utiliza transferencia de aprendizaje a partir de los pesos preentrenados de MobileNetV2 en ImageNet:

`MobileNet_V2_Weights.DEFAULT`

Estos pesos corresponden a `IMAGENET1K_V2` en torchvision.

El preentrenamiento permite aprovechar características visuales previamente aprendidas, como bordes, texturas y formas, evitando comenzar el aprendizaje desde parámetros aleatorios.

La última capa clasificadora se modifica para producir las 12 salidas correspondientes a las categorías de Gestify Vision.

```python
weights = MobileNet_V2_Weights.DEFAULT
model = mobilenet_v2(weights=weights)

model.classifier[1] = nn.Linear(
    model.last_channel,
    NUM_CLASSES
)
```

Se realiza fine-tuning completo, permitiendo actualizar todos los parámetros de la red durante el entrenamiento y adaptar las características aprendidas al reconocimiento de gestos.

### Configuración del modelo adaptado

| Característica | Valor |
|---|---|
| Arquitectura | MobileNetV2 |
| Imagen de entrada | RGB, 224 × 224 |
| Características antes del clasificador | 1.280 |
| Neuronas de salida | 12 |
| Parámetros totales | 2.239.244 |
| Parámetros entrenables | 2.239.244 |
| Estrategia | Fine-tuning completo |

Los parámetros del modelo adaptado son inferiores a los del modelo original debido a la sustitución de la capa clasificadora de 1.000 salidas por una de 12.

La verificación experimental de estos valores se encuentra en el apartado 4.2 del [cuaderno de entrenamiento](../notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb).

## 5. Función de pérdida: CrossEntropyLoss

Se selecciona CrossEntropyLoss porque Gestify Vision corresponde a un problema de clasificación multiclase con categorías mutuamente excluyentes.

Cada imagen tiene una única etiqueta real y el modelo genera 12 logits, uno por categoría.

La entropía cruzada para un lote de N imágenes se expresa como:

$$
\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}
\log(p_{i,y_i})
$$

Donde:

- $N$: número de imágenes del lote.
- $y_i$: clase real de la imagen $i$.
- $p_{i,y_i}$: probabilidad asignada a la clase correcta.

La probabilidad de una clase se obtiene mediante Softmax:

$$
p_{i,c}=\frac{e^{z_{i,c}}}
{\sum_{j=1}^{C}e^{z_{i,j}}}
$$

Donde $z_{i,c}$ representa el logit correspondiente a la clase $c$ y $C=12$.

CrossEntropyLoss penaliza las predicciones que asignan una baja probabilidad a la categoría correcta.

En PyTorch, esta función recibe directamente los logits y las etiquetas enteras. Por tanto, no se aplica Softmax explícitamente antes de calcular la pérdida.

```python
criterion = nn.CrossEntropyLoss()
```

Debido al balanceo del dataset, con 1.000 imágenes por categoría antes de la partición, se utiliza la función de pérdida sin ponderaciones adicionales por clase.

## 6. Optimizador y configuración de entrenamiento

Se utiliza Adam con una tasa de aprendizaje de 0,0001.

Adam ajusta adaptativamente las actualizaciones de los parámetros mediante estimaciones de los momentos de primer y segundo orden del gradiente.

La tasa de aprendizaje seleccionada permite realizar ajustes graduales sobre los pesos preentrenados durante el fine-tuning.

| Hiperparámetro | Valor |
|---|---|
| Optimizador | Adam |
| Learning rate | 0,0001 |
| Batch size | 32 |
| Épocas | 20 |
| Semilla | 42 |
| Función de pérdida | CrossEntropyLoss |
| Métrica de selección | Macro F1 de validación |

La configuración completa se encuentra en [config.json](../configs/config.json).

## 7. Métrica principal: Macro F1

Se selecciona Macro F1 como métrica principal porque permite evaluar el desempeño de las 12 categorías considerando tanto la precisión como la sensibilidad de cada clase.

### Precision

Mide la proporción de predicciones de una clase que son correctas.

$$
Precision_c=\frac{TP_c}{TP_c+FP_c}
$$

### Recall

Mide la proporción de imágenes de una clase que fueron identificadas correctamente.

$$
Recall_c=\frac{TP_c}{TP_c+FN_c}
$$

### F1-score

Es la media armónica entre Precision y Recall.

$$
F1_c=2\frac{Precision_c\cdot Recall_c}
{Precision_c+Recall_c}
$$

### Macro F1

Corresponde al promedio del F1-score de todas las categorías.

$$
Macro\ F1=\frac{1}{C}\sum_{c=1}^{C}F1_c
$$

En Gestify Vision, $C=12$.

Aunque el dataset se encuentra balanceado, Macro F1 sigue siendo apropiada porque considera simultáneamente los falsos positivos y los falsos negativos de cada categoría, asignando la misma importancia a todos los gestos.

Esto es relevante en una aplicación de comunicación asistida, donde confundir un gesto puede producir un mensaje diferente al que el usuario desea transmitir.

Por ejemplo, la categoría `three`, asociada al mensaje «Necesito agua», obtuvo un F1-score de 92,68 %, frente al Macro F1 global de 97,43 % en Test.

Este resultado evidencia que un buen rendimiento global no garantiza un desempeño uniforme en todas las categorías. Macro F1 complementa la evaluación global, mientras que las métricas individuales y la matriz de confusión permiten identificar específicamente los gestos con mayores dificultades.

## 8. Métricas complementarias

Además de Macro F1, se utilizan las siguientes métricas:

- **Accuracy:** proporción total de predicciones correctas.
- **Macro Accuracy (Balanced Accuracy):** promedio del Recall de todas las categorías.
- **Precision por clase:** permite identificar falsos positivos.
- **Recall por clase:** permite identificar falsos negativos.
- **F1-score por clase:** analiza el equilibrio entre Precision y Recall.
- **Matriz de confusión:** permite identificar los gestos que presentan mayores similitudes y errores de clasificación.

Debido a que el conjunto Test contiene 100 imágenes por categoría, Accuracy y Balanced Accuracy coinciden, salvo diferencias de redondeo.

## 9. Selección y rendimiento del modelo

El mejor modelo se selecciona exclusivamente mediante el mayor Macro F1 obtenido en validación.

En la ejecución definitiva, identificada como `20261206T172210_329513Z`, se selecciona la época 18 de las 20 ejecutadas.

El entrenamiento tuvo una duración de 33,76 minutos en GPU.

| Métrica | Train (época 18) | Valid (época 18) | Test |
|---|---:|---:|---:|
| Loss | 0,0255 | 0,0605 | 0,0907 |
| Accuracy | 99,17 % | 98,12 % | 97,42 % |
| Macro F1 | 99,17 % | 98,13 % | 97,43 % |

El modelo clasifica correctamente 1.169 de las 1.200 imágenes de Test.

La diferencia entre el Macro F1 de validación y Test es aproximadamente de 0,70 puntos porcentuales, lo que indica un rendimiento favorable sobre el conjunto reservado.

Sin embargo, estos resultados se limitan a la partición experimental utilizada. La ausencia de identificadores individuales de los participantes no permite garantizar una separación por persona entre los subconjuntos.

Los resultados se encuentran disponibles en:

- [Resumen de evaluación](../results/metrics/test_summary.json).
- [Reporte por clase](../results/metrics/test_classification_report.csv).
- [Curvas y métricas](../results/README.md).

## 10. Exportación y eficiencia computacional

La selección de MobileNetV2 también responde al objetivo de implementar un modelo ligero mediante ExecuTorch.

El modelo entrenado se exporta en Float32 utilizando el backend XNNPACK y conserva el 100 % de coincidencia en las clases predichas respecto al modelo original sobre las 1.200 imágenes de Test.

| Indicador | PyTorch | ExecuTorch | Reducción |
|---|---:|---:|---:|
| Tamaño del archivo (MiB) | 8,779 | 8,518 | 3,0 % |
| Latencia mediana (ms) | 27,791 | 7,804 | 71,9 % |
| RAM incremental (MiB) | 48,254 | 17,078 | 64,6 % |
| RAM pico del proceso (MiB) | 923,852 | 892,293 | 3,4 % |

La exportación permite obtener un factor de aceleración aproximado de 3,56 veces bajo las condiciones experimentales registradas.

Estos resultados respaldan la viabilidad de utilizar MobileNetV2 junto con ExecuTorch para una aplicación interactiva con inferencia en CPU.

No constituyen una comparación experimental frente a las demás arquitecturas candidatas.

Los procedimientos y condiciones del benchmark se documentan en el [cuaderno de ExecuTorch](../notebooks/02_Gestify_ExecuTorch.ipynb) y en los [resultados del benchmark](../results/metrics/benchmark_summary.csv).

## 11. Conclusión

MobileNetV2, CrossEntropyLoss y Macro F1 constituyen una combinación adecuada para los objetivos de Gestify Vision.

La arquitectura proporciona un modelo ligero, la función de pérdida permite optimizar la clasificación multiclase y Macro F1 facilita la evaluación equilibrada de los gestos.

Los resultados experimentales respaldan la selección técnica, con un Macro F1 de 97,43 % en Test y una reducción considerable de latencia tras la exportación mediante ExecuTorch.

El sistema representa un prototipo académico de comunicación asistida y no un dispositivo médico validado.

## 12. Referencias

1. PyTorch. [Torchvision: MobileNetV2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html).
2. PyTorch. [Torchvision: MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
3. PyTorch. [Torchvision: ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
4. PyTorch. [Torchvision: EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html).
5. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. y Chen, L. C. (2018). [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381).
6. PyTorch. [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
7. Scikit-learn. [F1-score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).
8. Kingma, D. P. y Ba, J. (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
9. Material académico de Procesamiento Digital de Imágenes. Universidad Nacional de Colombia, sede Manizales. Clases 6, 9 y 12.
