# Gestify Vision ✋

Reconocimiento de gestos estáticos de la mano con visión por computador, para que una persona pueda hacer solicitudes simples sin tocar un teclado, un mouse o una pantalla.

Proyecto final de **Procesamiento Digital de Imágenes**, Universidad Nacional de Colombia, sede Manizales. Tarea: **clasificación multiclase de imágenes** (11 gestos + `no_gesture`) · PyTorch → ExecuTorch → interfaz de predicción en Google Colab. Entrega y sustentación: **viernes 11 de diciembre de 2026**.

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

Si la clase es `no_gesture` o la confianza queda bajo el umbral de [la configuración](configs/config.json), la interfaz muestra «Gesto no reconocido» ([contrato de predicción](contracts/v1/README.md#predicción)).

## Datos

[HaGRID Classification 512p (cj-mills)](https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k): 153.735 imágenes, 19 clases, licencia CC BY-SA 4.0. Es una versión para clasificación de HaGRID (Kapitanov, Makhlyarchuk y Kvanchiani). Detalle en [docs/DATASET.md](docs/DATASET.md).

- Se usan 12 clases y **1.000 imágenes por clase**, elegidas al azar con semilla 42, de la revisión fijada `70afa88…` del dataset.
- División estratificada **70 / 20 / 10**: 8.400 train · 2.400 valid · 1.200 test (100 por clase).
- Se descartan duplicados exactos por hash SHA-256 (no se encontró ninguno).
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

| Conjunto / formato | Macro F1 | Accuracy | Tamaño | Latencia (CPU, batch 1) |
| --- | --- | --- | --- | --- |
| Validación (época 16 de 20) | 0,9796 | 0,9796 | — | — |
| Test, PyTorch | pendiente (GV-05) | pendiente (GV-05) | pendiente (GV-12) | pendiente (GV-12) |
| Test, ExecuTorch FP32 | pendiente (GV-11) | pendiente (GV-11) | pendiente (GV-12) | pendiente (GV-12) |
| Test, ExecuTorch INT8 (opcional) | pendiente (GV-11) | pendiente (GV-11) | pendiente (GV-12) | pendiente (GV-12) |

Curvas de entrenamiento: [pérdida](results/figures/train_valid_loss.png), [Macro F1](results/figures/train_valid_macro_f1.png) y [accuracy](results/figures/train_valid_accuracy.png), extraídas de la sección 8 del [cuaderno 01](notebooks/01_datos_y_entrenamiento.ipynb). La pérdida de validación llega a su mínimo (0,0646) en la época 16; después sube levemente mientras la de train sigue bajando. Valores en [results/metrics/validation_baseline.json](results/metrics/validation_baseline.json).

Demo: interfaz de predicción en Google Colab (pendiente, [docs/INTERFAZ.md](docs/INTERFAZ.md)).

## Estructura

```
gestify-vision/
├── notebooks/
│   ├── 01_datos_y_entrenamiento.ipynb    # datos, entrenamiento y curvas (línea base)
│   ├── 02_evaluacion_test.ipynb          # c) evaluación en test (plantilla)
│   └── 03_exportacion_executorch.ipynb   # d) ExecuTorch y benchmark (plantilla)
├── configs/config.json   # fuente única: clases, mensajes, preprocesamiento, revisión del dataset, umbral
├── contracts/v1/         # esquemas JSON de lo que se intercambia entre frentes
├── src/gestify/          # código compartido: configuración, dataset, transformaciones, modelo, métricas
├── scripts/
│   ├── prepare_dataset.py   # regenera exactamente la división del cuaderno 01 y el manifiesto
│   └── check_setup.py       # verifica el entorno; crea un modelo de prueba para desarrollar
├── data/                 # instrucciones de datos y manifiesto de muestras
├── models/               # .pth entrenado y .pte exportados (versionados)
├── results/              # figuras, métricas, predicciones y benchmark
├── tests/                # pruebas ligeras (corren en GitHub Actions)
├── docs/                 # rúbrica, trazabilidad, protocolos, interfaz y presentación
├── SPEC.md · PLAN.md     # especificación y plan con cronograma y riesgos
└── TASKS.md              # tareas GV-01 a GV-18, dependencias, criterios y estado
```

`configs/config.json` es la única fuente del orden de las clases y del preprocesamiento; `src/gestify` la lee, y la evaluación, la exportación y la interfaz la importan de ahí para dar el mismo resultado.

## Cómo reproducir

El entrenamiento corre en Google Colab con GPU T4 (unos 28 minutos).

```bash
git clone https://github.com/Jugranada/gestify-vision.git
cd gestify-vision
pip install -r requirements/training.txt
python scripts/check_setup.py --no-pretrained   # verifica el entorno
python scripts/prepare_dataset.py               # descarga HaGRID (~3,8 GB), crea gestify_dataset/ y el manifiesto
```

1. **Entrenamiento:** [cuaderno 01](notebooks/01_datos_y_entrenamiento.ipynb) → `models/gestify_mobilenetv2.pth`.
2. **Evaluación en test:** [cuaderno 02](notebooks/02_evaluacion_test.ipynb) → `results/metrics/test_report.json`, predicciones y matriz de confusión.
3. **Exportación:** [cuaderno 03](notebooks/03_exportacion_executorch.ipynb) → `models/*.pte` y `results/metrics/benchmark.json`. Usa `requirements/export.txt` (`executorch` 1.6.0 con `torch` 2.15.0): en Colab hay que reiniciar la sesión después de instalarlo.
4. **Interfaz de predicción:** en Google Colab ([docs/INTERFAZ.md](docs/INTERFAZ.md)).

Pruebas ligeras (no necesitan PyTorch):

```bash
pip install -r requirements/development.txt
python -m unittest discover -s tests -v
```

## Equipo

| Integrante | Frente |
| --- | --- |
| Juan Esteban Granada Cardona | Por definir |
| Julian David Morales Pineda | Por definir |
| Mariana Zuluaga Yepes | Por definir |
| Thomas Piedrahita Jaramillo | Por definir |

Los cuatro frentes (datos y evaluación, entrenamiento, exportación, interfaz), sus tareas y el esfuerzo estimado están en [TASKS.md](TASKS.md). Forma de trabajo y traspasos: [docs/INTEGRACION_EQUIPO.md](docs/INTEGRACION_EQUIPO.md).

## Créditos

Datos: HaGRID — Alexander Kapitanov, Andrey Makhlyarchuk y Karina Kvanchiani ([hukenovs/hagrid](https://github.com/hukenovs/hagrid)); versión de clasificación publicada por `cj-mills` en Hugging Face. Licencia CC BY-SA 4.0.

La organización por especificación, plan, tareas y contratos se inspiró en [Proyecto_PLN](https://github.com/sillHD/Proyecto_PLN/tree/main).
