# Gestify Vision ✋

**Memoria técnica del proyecto final de Procesamiento Digital de Imágenes**  
Universidad Nacional de Colombia · Sede Manizales · 2026-2  
Sustentación · 11 de diciembre de 2026

[**Abrir la demo pública en Gradio**](https://1a829408de9b00ec85.gradio.live/) · [Ejecutar el cuaderno 03 en Colab](https://colab.research.google.com/github/Jugranada/gestify-vision/blob/bdf2261af34e20708c9e5276a44b73986fdac803/notebooks/03_Gestify_Interfaz_Colab.ipynb)

El enlace de Gradio depende de la sesión que aloja la aplicación. El cuaderno 03 permite generar un enlace nuevo en un entorno CPU.

## Resumen

Gestify Vision es un prototipo de comunicación asistida que convierte una foto de la mano en un mensaje predefinido. El equipo preparó un subconjunto de HaGRID, ajustó MobileNetV2 en PyTorch, reservó un conjunto de test para la evaluación final y exportó el modelo con ExecuTorch. La interfaz en Gradio ejecuta el modelo exportado y permite comprobar sus predicciones con las muestras de la evaluación.

[Problema y objetivo](#problema-y-objetivo) · [Dataset](#dataset-y-preprocesamiento) · [Entrenamiento](#modelo-y-entrenamiento) · [Evaluación](#evaluación-en-test) · [Exportación](#exportación-y-benchmark) · [Demo](#interfaz-y-demostración) · [Reproducción](#cómo-reproducir-el-proyecto)

## Problema y objetivo

Una persona con dificultades del habla que conserva movimiento voluntario de la mano puede recurrir a un gesto para comunicar un estado o una solicitud. El proyecto explora esa forma de interacción con mensajes como «Necesito agua», «Estoy bien» y «Necesito asistencia».

El objetivo fue **identificar un gesto estático en una imagen RGB y traducirlo a un mensaje**. Se eligió clasificación multiclase porque la unidad de decisión es la imagen completa y la salida esperada es una sola categoría. El alcance comprende once gestos acordados y la categoría `no_gesture`, que representa imágenes sin un gesto válido del catálogo. [Especificación y criterios de aceptación](SPEC.md)

![Flujo de Gestify Vision desde la imagen de entrada hasta el mensaje](docs/diagrama_proyecto.png)

### Gestos y mensajes

Los índices de salida son los mismos en el entrenamiento, la evaluación y la interfaz. [Configuración canónica](configs/config.json)

| ID | Clase | Gesto | Mensaje |
| ---: | --- | --- | --- |
| 0 | `like` | Pulgar arriba | Estoy bien |
| 1 | `dislike` | Pulgar abajo | No me siento bien |
| 2 | `stop` | Palma abierta | Detener |
| 3 | `ok` | Señal de OK | Entendido |
| 4 | `call` | Señal de llamada | Necesito asistencia |
| 5 | `fist` | Puño cerrado | Cancelar |
| 6 | `rock` | Cuernos | Necesito cambiar de posición |
| 7 | `peace` | Señal de paz | Continuar |
| 8 | `mute` | Señal de silencio | Silencio |
| 9 | `three` | Tres dedos | Necesito agua |
| 10 | `four` | Cuatro dedos | Necesito descansar |
| 11 | `no_gesture` | Sin gesto válido | Gesto no reconocido |

## Dataset y preprocesamiento

La fuente fue HaGRID Classification 512p, publicada por Christian Mills, con **153.735 imágenes y 19 clases** bajo licencia CC BY-SA 4.0. Se fijó la revisión `70afa88` y se seleccionaron **1.000 imágenes de cada una de las 12 clases** con semilla 42, para un total de 12.000. La división estratificada conservó el mismo número de muestras por clase en cada conjunto. [Ficha del dataset](https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k)

| Partición | Proporción | Imágenes por clase | Total | Uso |
| --- | ---: | ---: | ---: | --- |
| Entrenamiento | 70 % | 700 | 8.400 | Ajustar los pesos |
| Validación | 20 % | 200 | 2.400 | Seleccionar el checkpoint por Macro F1 |
| Test | 10 % | 100 | 1.200 | Evaluar el modelo seleccionado y reproducir predicciones |

El cuaderno detectó duplicados exactos mediante un SHA-256 de las dimensiones y los píxeles RGB antes de guardar los JPEG. El manifiesto registra el índice de origen, la clase, la partición, la ruta y el SHA-256 de cada JPEG. Así se identifica qué imagen produjo cada predicción de test. [Preparación de datos](docs/DATASET.md) · [Manifiesto](data/manifests/dataset_manifest.csv)

La transformación de evaluación convierte a RGB, redimensiona a **224 × 224**, escala los píxeles a `[0, 1]` y normaliza con la media de ImageNet `[0.485, 0.456, 0.406]` y la desviación `[0.229, 0.224, 0.225]`. Validación, test e interfaz comparten esa transformación. El entrenamiento incorpora volteo horizontal con probabilidad 0,5, rotación de hasta ±15°, traslación de hasta 8 %, escala entre 0,9 y 1,1, y variaciones de brillo y contraste de hasta 0,2. [Transformaciones en código](src/gestify/data.py)

## Modelo y entrenamiento

Se escogió **MobileNetV2** por su costo de cómputo y su compatibilidad con la ejecución en CPU. Sus bloques residuales invertidos usan convoluciones separables en profundidad para reducir operaciones. Se cargaron los pesos preentrenados en ImageNet, se reemplazó la última capa lineal por una de 12 salidas y se ajustaron los **2.239.244 parámetros** del modelo. La comparación con otras arquitecturas se documentó con las referencias de torchvision para ImageNet. [Justificación y tabla de arquitecturas](docs/ARQUITECTURA.md)

El modelo recibe un tensor `[N, 3, 224, 224]` y devuelve 12 logits por imagen. Se usó `CrossEntropyLoss` porque cada imagen tiene una etiqueta. La pérdida penaliza asignar una probabilidad baja a la clase correcta y recibe directamente los logits. **Macro F1** promedia el F1 de las 12 clases con el mismo peso, de modo que todas aportan por igual al criterio de selección del checkpoint.

| Parámetro | Valor |
| --- | --- |
| Optimizador | Adam |
| Tasa de aprendizaje | `1e-4` |
| Tamaño de lote | 32 |
| Semilla | 42 |
| Épocas | 20 |
| Duración registrada en GPU | 33,76 min |
| Checkpoint seleccionado | Época 18, mayor Macro F1 de validación |

### Curvas y selección del checkpoint

La pérdida de entrenamiento descendió de 1,3490 en la primera época a 0,0183 en la última. El Macro F1 de validación alcanzó su máximo de **0,9813 en la época 18**, con una pérdida de 0,0605. Se restauró ese checkpoint para medir el rendimiento en test. [Historial de las 20 épocas](models/training_history.csv) · [Cuaderno 01](notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb)

![Pérdida de entrenamiento y validación durante 20 épocas](results/figures/train_valid_loss.png)

![Macro F1 de entrenamiento y validación durante 20 épocas](results/figures/train_valid_macro_f1.png)

## Evaluación en test

La ejecución `20261206T172210_329513Z` evaluó las **1.200 imágenes reservadas** con el modelo en modo evaluación, orden fijo y preprocesamiento determinista. Hubo **1.169 aciertos y 31 errores**. [Protocolo de evaluación](docs/EVALUACION.md) · [Predicciones por imagen](results/metrics/originales/test_predictions.csv)

| Métrica | Resultado |
| --- | ---: |
| Exactitud (accuracy) | 97,42 % |
| Exactitud balanceada | 97,42 % |
| Macro F1 | 0,9743 |
| Pérdida | 0,0907 |

### Rendimiento por clase

Cada clase aporta 100 imágenes al test. [Reporte de clasificación](results/metrics/test_classification_report.csv)

| Clase | Precisión | Recall | F1 |
| --- | ---: | ---: | ---: |
| `like` | 0,9423 | 0,9800 | 0,9608 |
| `dislike` | 1,0000 | 0,9900 | 0,9950 |
| `stop` | 0,9900 | 0,9900 | 0,9900 |
| `ok` | 1,0000 | 0,9900 | 0,9950 |
| `call` | 0,9896 | 0,9500 | 0,9694 |
| `fist` | 0,9899 | 0,9800 | 0,9849 |
| `rock` | 0,9900 | 0,9900 | 0,9900 |
| `peace` | 0,9789 | 0,9300 | 0,9538 |
| `mute` | 1,0000 | 0,9800 | 0,9899 |
| `three` | 0,9048 | 0,9500 | 0,9268 |
| `four` | 0,9505 | 0,9600 | 0,9552 |
| `no_gesture` | 0,9615 | 1,0000 | 0,9804 |

`three` obtuvo el menor F1. Las confusiones más frecuentes fueron `peace → three` en 5 muestras, `three ↔ four` en 4 por sentido y `call → like` en 4. Esta última cambia el mensaje de «Necesito asistencia» a «Estoy bien». El modelo reconoció las 100 imágenes de `no_gesture` y asignó esa clase a 4 imágenes de gestos válidos. [Matriz en CSV](results/metrics/originales/confusion_matrix.csv) · [Ejemplos de aciertos](results/figures/test_correctas.png) · [Ejemplos de errores](results/figures/test_incorrectas.png)

![Matriz de confusión del test con clases reales en filas y predicciones en columnas](results/figures/test_confusion_matrix.png)

## Exportación y benchmark

El cuaderno 02 recupera el checkpoint `gestify_mobilenetv2.pth`, verifica el conjunto de test con su manifiesto y reconstruye MobileNetV2 en CPU. Captura el grafo con `torch.export`, aplica `to_edge_transform_and_lower` con `XnnpackPartitioner` y genera el programa **ExecuTorch FP32 con XNNPACK**. El `.pte` recibe una imagen como tensor `[1, 3, 224, 224]` y devuelve 12 logits. [Cuaderno 02](notebooks/02_Gestify_ExecuTorch.ipynb) · [Exportación](docs/EXPORTACION.md)

PyTorch y ExecuTorch eligieron **la misma clase en las 1.200 imágenes**. La mayor diferencia absoluta entre logits fue de 4,22 × 10⁻⁵. El Macro F1 se mantuvo en 0,9743 tras la exportación. [Reporte de paridad](results/metrics/executorch_parity.json)

El benchmark ejecutó cada modelo en un proceso separado, con un núcleo de CPU, un hilo y la misma entrada FP32 de una imagen. Se hicieron 30 iteraciones de calentamiento y 100 mediciones por corrida. El resumen usa la mediana de tres corridas por modelo. La latencia corresponde a la inferencia con el tensor ya preparado. [Protocolo y código del benchmark](results/README.md#repetir-el-benchmark)

| Indicador | PyTorch FP32 | ExecuTorch FP32 | Reducción |
| --- | ---: | ---: | ---: |
| Latencia mediana | 27,79 ms | 7,80 ms | 71,9 % |
| RAM incremental del modelo | 48,25 MiB | 17,08 MiB | 64,6 % |
| RAM pico del proceso | 923,85 MiB | 892,29 MiB | 3,4 % |
| Tamaño en disco | 8,78 MiB | 8,52 MiB | 3,0 % |

La inferencia exportada fue **3,56 veces más rápida** bajo esas condiciones. La reducción de RAM incremental mide la diferencia sobre la línea base del proceso, mientras que la RAM pico también incluye el entorno de ejecución. Los tiempos absolutos corresponden a la CPU usada en Colab. [Corridas del benchmark](results/metrics/benchmark_runs.csv) · [Medianas y reducciones](results/metrics/benchmark_summary.csv)

## Interfaz y demostración

La aplicación valida el SHA-256 del modelo y el catálogo de test al arrancar. En la pestaña **Conjunto de prueba** se puede buscar una de las 1.200 imágenes por clase o índice, elegirla al azar y comparar su etiqueta con la predicción. En **Imagen propia** se puede cargar una foto o capturarla con la webcam cuando esté disponible. [Código de la aplicación](app.py) · [Guía de interfaz](docs/INTERFAZ.md)

La predicción compone el preprocesamiento de la imagen con MobileNetV2. La interfaz aplica `softmax` a los logits, toma la clase de mayor puntuación y usa su índice para recuperar el mensaje. Muestra el gesto, la confianza, las tres clases más probables y el tiempo del modelo. `no_gesture` produce «Gesto no reconocido». Si la confianza cae por debajo de 0,70, aparece un aviso y se conserva la predicción, porque el umbral sigue pendiente de calibración. [Lógica de inferencia](src/gestify/inference.py)

La API local de Gradio reprodujo **20 de 20 predicciones archivadas** y el runtime de la app reprodujo el resultado de las 1.200 imágenes. En la prueba pública se clasificó la muestra `test/like/28239.jpg` y la app devolvió «Pulgar arriba» y «Estoy bien». [Registro de verificación](results/metrics/interface_validation.json) · [Prueba pública en el PR #3](https://github.com/Jugranada/gestify-vision/pull/3)

## Cómo reproducir el proyecto

| Etapa | Entorno y procedimiento |
| --- | --- |
| Entrenar y evaluar | Ejecutar el cuaderno 01 en Colab con GPU. Genera los pesos, las curvas, las métricas, el manifiesto y el respaldo de la ejecución en Drive. [Cuaderno 01](notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) |
| Exportar y medir | Ejecutar el cuaderno 02 en una sesión CPU aparte. Recupera el respaldo, verifica test, genera el `.pte` y compara PyTorch con ExecuTorch 1.6.0. Si Colab solicita reiniciar tras la instalación, continuar desde el apartado 14.1. [Cuaderno 02](notebooks/02_Gestify_ExecuTorch.ipynb) |
| Lanzar la demo | Ejecutar el cuaderno 03 en Colab con CPU. Clona el repo, instala las dependencias, descarga y verifica `test.zip`, y abre Gradio con `share=True`. [Cuaderno 03](notebooks/03_Gestify_Interfaz_Colab.ipynb) |

Para usar la interfaz se pueden recuperar directamente los modelos de la ejecución definitiva. Volver a entrenar genera una ejecución nueva cuyos resultados pueden variar.

### Inferencia y pruebas locales

Usa Python 3.12 o 3.13. Clona el repositorio y abre su carpeta. Descarga `test.zip` y extráelo en `gestify_test/` de manera que exista `gestify_test/test/`. [Release v1.0 con las imágenes de test](https://github.com/Jugranada/gestify-vision/releases/tag/v1.0)

```bash
git clone https://github.com/Jugranada/gestify-vision.git
cd gestify-vision
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu
python -m pip install -r requirements/interface.txt
python app.py --test-dir gestify_test
```

Con la app en ejecución, el siguiente comando comprueba 20 predicciones de la API contra el registro oficial.

```bash
python scripts/verify_interface.py http://127.0.0.1:7860 --test-dir gestify_test
```

Las pruebas ligeras comprueban los contratos, la configuración, los artefactos y la coherencia de los reportes.

```bash
python -m pip install -r requirements/development.txt
python -m unittest discover -s tests -v
```

### Archivos y evidencias

| Archivo o carpeta | Contenido |
| --- | --- |
| [Configuración](configs/config.json) y [código compartido](src/gestify/) | Clases, mensajes, transformaciones, modelo, métricas e inferencia |
| [Modelos y metadatos](models/README.md) | Checkpoint `.pth`, programa `.pte`, historial de entrenamiento y versiones |
| [Hashes de los modelos](models/SHA256SUMS) | SHA-256 de los dos artefactos publicados |
| [Resultados](results/README.md) | Curvas, matriz de confusión, predicciones, paridad y benchmark |
| [Contratos de datos](contracts/v1/README.md) | Esquemas de manifiesto, predicción y resultados |
| [Plan](PLAN.md), [tareas](TASKS.md) y [trazabilidad](docs/MATRIZ_TRAZABILIDAD.md) | Organización del trabajo y vínculo entre requisitos, código y evidencia |
| [Guía de sustentación](docs/PRESENTACION.md) | Contenido de la exposición y recorrido de la demostración |

## Alcance de los resultados

Las métricas describen el rendimiento sobre la partición por imagen del proyecto. La versión de HaGRID usada publica imágenes y etiquetas sin identificar a los participantes, por lo que una misma persona puede aparecer en conjuntos distintos. La confianza de `softmax` es una puntuación del clasificador. La aplicación se evaluó como prototipo académico de comunicación con gestos estáticos. [Limitaciones del dataset](docs/DATASET.md) · [Alcance funcional](SPEC.md)

## Equipo y créditos

| Integrante | Aporte |
| --- | --- |
| Mariana Zuluaga Yepes | Preparación de datos, entrenamiento, evaluación en test, exportación y benchmark |
| Thomas Piedrahita Jaramillo | Interfaz de Gradio en Colab, verificación y demostración |
| Julian David Morales Pineda | Justificación y comparación de arquitecturas, diseño e integración de la presentación |
| Juan Esteban Granada Cardona | Organización del repositorio, integración de artefactos y documentación |

La base original HaGRID es de Alexander Kapitanov, Andrey Makhlyarchuk y Karina Kvanchiani. La adaptación para clasificación es de Christian Mills y está publicada bajo CC BY-SA 4.0. [HaGRID original](https://github.com/hukenovs/hagrid) · [Adaptación empleada](https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k)

El flujo de exportación y despliegue sigue los materiales «Clase 12 – ExecuTorch» y «Parte 2 · Despliegue con Gradio» del profesor Lucas Iturriago. La organización del trabajo tomó como referencia el repositorio Proyecto_PLN. [Guía del profesor](docs/REQUERIMIENTOS_PROFESOR.md) · [Proyecto_PLN](https://github.com/sillHD/Proyecto_PLN/tree/main)
