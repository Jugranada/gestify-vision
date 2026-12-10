# Gestify Vision ✋

**[Abrir la demo en vivo](https://1a829408de9b00ec85.gradio.live/)** · [Abrir el cuaderno 03 en Colab](https://colab.research.google.com/github/Jugranada/gestify-vision/blob/bdf2261af34e20708c9e5276a44b73986fdac803/notebooks/03_Gestify_Interfaz_Colab.ipynb)

El enlace de Gradio funciona mientras la sesión de Colab está activa. Si caduca, ejecuta el cuaderno 03 en CPU para generar un enlace nuevo.

Reconocimiento de gestos estáticos de la mano con visión por computador, para que una persona pueda hacer solicitudes simples sin tocar un teclado, un mouse o una pantalla.

Proyecto final de **Procesamiento Digital de Imágenes**, Universidad Nacional de Colombia, sede Manizales. Tarea: **clasificación multiclase de imágenes** (11 gestos + `no_gesture`) · PyTorch → ExecuTorch → interfaz Gradio en Google Colab. Entrega y sustentación: **viernes 11 de diciembre de 2026**.

![Diagrama del proyecto](docs/diagrama_proyecto.png)

## Problema

En algunos entornos de salud, los dispositivos de entrada tradicionales son una limitación para ciertas personas. Gestify Vision asocia posiciones estáticas de la mano con mensajes sencillos, como un mecanismo alternativo de interacción sin contacto. Es un prototipo académico de accesibilidad: no sustituye sistemas de comunicación clínica. Especificación completa en [SPEC.md](SPEC.md).

**¿Por qué clasificación?** Cada imagen contiene un solo gesto y lo que importa es *cuál* es, no *dónde* está. Detección o segmentación agregarían costo de anotación y de cómputo sin cambiar la respuesta, y la clasificación es la tarea más liviana de exportar a un dispositivo.

| Gesto | Mensaje | Gesto | Mensaje |
| --- | --- | --- | --- |
| `like` | Estoy bien | `rock` | Necesito cambiar de posición |
| `dislike` | No me siento bien | `peace` | Continuar |
| `stop` | Detener | `mute` | Silencio |
| `ok` | Entendido | `three` | Necesito agua |
| `call` | Necesito asistencia | `four` | Necesito descansar |
| `fist` | Cancelar | `no_gesture` | Gesto no reconocido |

## Datos

[HaGRID Classification 512p (cj-mills)](https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k): 153.735 imágenes, 19 clases, licencia CC BY-SA 4.0. Es una versión para clasificación de HaGRID (Kapitanov, Makhlyarchuk y Kvanchiani). Detalle en [docs/DATASET.md](docs/DATASET.md).

- 12 clases y **1.000 imágenes por clase**, elegidas al azar con semilla 42.
- División estratificada **70 / 20 / 10**: 8.400 train · 2.400 valid · 1.200 test (100 por clase), sin duplicados exactos.
- Manifiesto con SHA-256 de cada imagen en la ejecución definitiva.
- Limitación: el dataset no trae el identificador de la persona, así que una misma persona puede aparecer en train y en test.

## Modelo

| Componente | Elección | Por qué |
| --- | --- | --- |
| Arquitectura | MobileNetV2 preentrenada en ImageNet, capa final a 12 clases (2,24 M de parámetros), ajuste fino completo | Liviana, diseñada para dispositivos con recursos limitados y exportable a ExecuTorch |
| Entrada | RGB 224 × 224, normalización de ImageNet | Requisito del modelo preentrenado |
| Augmentation | Volteo horizontal, rotación ±15°, traslación 8 %, escala 0,9–1,1, brillo y contraste ±0,2 | Robustez a pose e iluminación |
| Loss | Cross-Entropy | Una sola clase por imagen |
| Optimizador | Adam, lr 1e-4, batch 32, 20 épocas | Fine-tuning gradual |
| Métrica principal | Macro F1 | Pesa igual a todos los gestos |
| Selección | Época con mayor Macro F1 de validación | Evita quedarse con la última época si hay sobreajuste |

Justificación ampliada en [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md).

## Resultados

Ejecución definitiva `20261206T172210_329513Z` (cuadernos [01](notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) y [02](notebooks/02_Gestify_ExecuTorch.ipynb)).

| Conjunto | Macro F1 | Accuracy | Pérdida |
| --- | --- | --- | --- |
| Validación (mejor época, 18 de 20) | 0,9813 | 0,9812 | 0,0605 |
| Test, PyTorch FP32 (1.200 imágenes) | 0,9743 | 0,9742 | 0,0907 |
| Test, ExecuTorch FP32 | 0,9743 | 0,9742 | — |

| ExecuTorch frente a PyTorch (CPU, 1 núcleo, batch 1, mediana de 3 procesos) | PyTorch | ExecuTorch | Reducción |
| --- | --- | --- | --- |
| Latencia mediana | 27,79 ms | 7,80 ms | 71,9 % (3,56×) |
| RAM incremental del modelo | 48,25 MiB | 17,08 MiB | 64,6 % |
| RAM pico del proceso | 923,85 MiB | 892,29 MiB | 3,4 % |
| Tamaño en disco | 8,78 MiB | 8,52 MiB | 3,0 % |

Las predicciones de ExecuTorch coinciden con las de PyTorch en el 100 % del test. Curvas, matriz de confusión, ejemplos y gráficas del benchmark en [results/](results/README.md); protocolos en [docs/EVALUACION.md](docs/EVALUACION.md) y [docs/EXPORTACION.md](docs/EXPORTACION.md).

Demo: [cuaderno 03 de Gradio en Colab](notebooks/03_Gestify_Interfaz_Colab.ipynb), con el modelo `.pte`, selector del test oficial y carga de imágenes. El cuaderno genera el enlace público temporal y comprueba las predicciones mediante `gradio_client`. [Guía de la interfaz](docs/INTERFAZ.md).

### Artefactos de la ejecución definitiva

| Qué | Dónde | SHA-256 |
| --- | --- | --- |
| Pesos PyTorch (época 18) | [`models/gestify_mobilenetv2.pth`](models/README.md) | `ca493a02…81ef7375` |
| Modelo ExecuTorch FP32 + XNNPACK | [`models/gestify_mobilenetv2.pte`](models/README.md) | `7e362b80…529684eb` |
| Configuración, historial y versiones del entrenamiento | [`models/`](models/README.md) | — |
| Reportes originales (predicciones por imagen, matriz, benchmark) | [`results/metrics/originales/`](results/README.md#archivos-originales-de-la-ejecución) | — |
| Manifiesto de las 12.000 imágenes | [`data/manifests/dataset_manifest.csv`](data/manifests/README.md) | uno por imagen |
| 1.200 imágenes de test (`test.zip`, 53 MB) | [Release v1.0](https://github.com/Jugranada/gestify-vision/releases/tag/v1.0) | en el manifiesto |

Los hashes completos están en [`models/SHA256SUMS`](models/SHA256SUMS). Con estos archivos, el `.pth` y el `.pte` reproducen las 1.200 predicciones guardadas del test ([verificación](models/README.md#verificación-hecha-al-subirlos-8-de-diciembre)).

## Estructura

```
gestify-vision/
├── notebooks/
│   ├── 01_Gestify_Entrenamiento_Evaluacion.ipynb   # datos, entrenamiento, curvas, test y respaldo en Drive
│   ├── 02_Gestify_ExecuTorch.ipynb                 # exportación FP32, paridad y benchmark
│   └── 03_Gestify_Interfaz_Colab.ipynb             # instalación, catálogo, demo y verificación
├── app.py                # interfaz Gradio con ExecuTorch
├── configs/config.json   # fuente única: clases, mensajes, preprocesamiento, revisión del dataset
├── contracts/v1/         # esquemas JSON de lo que se intercambia
├── src/gestify/          # código compartido: configuración, dataset, transformaciones, modelo, métricas
├── scripts/              # prepare_dataset.py (regenera la división) y check_setup.py
├── data/                 # instrucciones de datos y manifiesto
├── models/               # .pth y .pte de la ejecución definitiva
├── results/              # figuras y métricas de la ejecución definitiva
├── tests/                # pruebas ligeras (corren en GitHub Actions)
├── docs/                 # rúbrica, trazabilidad, evaluación, exportación, interfaz y presentación
├── SPEC.md · PLAN.md     # especificación y plan con cronograma y riesgos
└── TASKS.md              # tareas, responsables y estado
```

## Cómo reproducir

Para usar o evaluar el modelo no hace falta entrenar: los pesos están en `models/` y las imágenes de test en la [Release v1.0](https://github.com/Jugranada/gestify-vision/releases/tag/v1.0). Volver a correr el cuaderno 01 crea una ejecución nueva, con pesos y cifras que pueden variar un poco respecto a las reportadas.

1. **Entrenamiento y evaluación** — [cuaderno 01](notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) en Colab con GPU (unos 34 minutos). Guarda la ejecución en `MyDrive/GestifyVision/runs/<RUN_ID>/` con pesos, configuración, historial, manifiesto, `test.zip` y reportes, y actualiza `latest_run.txt`.
2. **Exportación y benchmark** — [cuaderno 02](notebooks/02_Gestify_ExecuTorch.ipynb) en una sesión aparte de Colab con CPU. Recupera la ejecución de Drive (o del ZIP), verifica los SHA-256 del test, exporta el `.pte`, compara con PyTorch y mide latencia y RAM. Instala `executorch` 1.6.0 (exige `torch` 2.15.0), así que hay que reiniciar la sesión tras la instalación.
3. **Interfaz** — abrir el [cuaderno 03](notebooks/03_Gestify_Interfaz_Colab.ipynb) en Colab y ejecutar las celdas en un entorno CPU. El cuaderno descarga y verifica `test.zip`, carga el `.pte` y genera un enlace de Gradio. [Ejecución local y verificación](docs/INTERFAZ.md).

Pruebas ligeras (no necesitan PyTorch):

```bash
pip install -r requirements/development.txt
python -m unittest discover -s tests -v
```

## Equipo

| Integrante | Trabajo |
| --- | --- |
| Mariana Zuluaga Yepes | Cuadernos 01 y 02: datos, entrenamiento, evaluación en test, exportación con ExecuTorch y benchmark; diapositiva 7 y revisión técnica |
| Thomas Piedrahita Jaramillo | Interfaz de Gradio en Colab, demo en vivo y video de respaldo |
| Julian David Morales Pineda | Presentación (diseño e integración), justificación de arquitectura con tabla comparativa, diapositivas 1 a 4 |
| Juan Esteban Granada Cardona | Repositorio, artefactos y README; diapositivas 5, 6 y 8 |

Tareas, fechas y estado en [TASKS.md](TASKS.md); forma de trabajo en [docs/INTEGRACION_EQUIPO.md](docs/INTEGRACION_EQUIPO.md).

## Créditos

Datos: HaGRID — Alexander Kapitanov, Andrey Makhlyarchuk y Karina Kvanchiani ([hukenovs/hagrid](https://github.com/hukenovs/hagrid)); versión de clasificación publicada por `cj-mills` en Hugging Face. Licencia CC BY-SA 4.0.

Metodología de exportación y despliegue basada en los cuadernos «Clase 12 – ExecuTorch» y «Parte 2 · Despliegue con Gradio» del profesor Lucas Iturriago. La organización por especificación, plan, tareas y contratos se inspiró en [Proyecto_PLN](https://github.com/sillHD/Proyecto_PLN/tree/main).
