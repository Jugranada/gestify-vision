# Gestify Vision ✋

Reconocimiento de gestos estáticos de la mano con visión por computador, para que una persona pueda hacer solicitudes simples sin tocar un teclado, un mouse o una pantalla.

Proyecto final de **Procesamiento Digital de Imágenes** · Tarea: **clasificación multiclase de imágenes** (11 gestos + `no_gesture`) · PyTorch → ExecuTorch → Hugging Face Spaces.

![Diagrama del proyecto](docs/diagrama_proyecto.png)

## Problema

En algunos entornos de salud, los dispositivos de entrada tradicionales son una limitación para ciertas personas. Gestify Vision asocia posiciones estáticas de la mano con mensajes sencillos, como un mecanismo alternativo de interacción sin contacto. Es un prototipo académico de accesibilidad: no sustituye sistemas de comunicación clínica.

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

[HaGRID Classification 512p (cj-mills)](https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k): 153.735 imágenes, 19 clases, licencia CC BY-SA 4.0. Es una versión para clasificación de HaGRID (Kapitanov, Makhlyarchuk y Kvanchiani).

- Se usan 12 clases y **1.000 imágenes por clase**, elegidas al azar con semilla 42.
- División estratificada **70 / 20 / 10**: 8.400 train · 2.400 valid · 1.200 test (100 por clase).
- Se descartan duplicados exactos por hash SHA-256 (no se encontró ninguno).
- Limitación: el dataset no trae el identificador de la persona, así que una misma persona puede aparecer en train y en test.

## Modelo

| Componente | Elección | Por qué |
| --- | --- | --- |
| Arquitectura | MobileNetV2 preentrenada en ImageNet, capa final a 12 clases (2,24 M de parámetros) | Liviana, diseñada para dispositivos con recursos limitados y exportable a ExecuTorch |
| Entrada | 224 × 224, normalización de ImageNet | Requisito del modelo preentrenado |
| Augmentation | Volteo horizontal, rotación ±15°, traslación 8 %, escala 0,9–1,1, brillo y contraste ±0,2 | Robustez a pose e iluminación |
| Loss | Cross-Entropy | Una sola clase por imagen |
| Optimizador | Adam, lr 1e-4, batch 32, 20 épocas | Fine-tuning gradual |
| Métrica principal | Macro F1 | Pesa igual a todos los gestos |
| Selección | Época con mayor Macro F1 de validación | Evita quedarse con la última época si hay sobreajuste |

## Resultados

| Conjunto / formato | Macro F1 | Accuracy | Tamaño | Latencia (CPU, batch 1) |
| --- | --- | --- | --- | --- |
| Validación (época 16 de 20) | 0,9796 | 0,9796 | — | — |
| Test, PyTorch | pendiente (c) | pendiente (c) | pendiente (d) | pendiente (d) |
| Test, ExecuTorch FP32 | pendiente (d) | pendiente (d) | pendiente (d) | pendiente (d) |
| Test, ExecuTorch INT8 | pendiente (d) | pendiente (d) | pendiente (d) | pendiente (d) |

Curvas de entrenamiento: sección 8 del cuaderno [`01_datos_y_entrenamiento.ipynb`](notebooks/01_datos_y_entrenamiento.ipynb). La pérdida de validación llega a su mínimo (0,0646) en la época 16; después sube levemente mientras la de train sigue bajando.

Demo: pendiente (enlace al Hugging Face Space).

## Estructura

```
gestify-vision/
├── notebooks/
│   ├── 01_datos_y_entrenamiento.ipynb    # datos, entrenamiento y curvas (hecho)
│   ├── 02_evaluacion_test.ipynb          # c) evaluación en test        → Julian
│   └── 03_exportacion_executorch.ipynb   # d) ExecuTorch + benchmark    → Mariana
├── src/gestify/          # código compartido: clases, mensajes, preprocesamiento, modelo, métricas
├── scripts/
│   ├── prepare_dataset.py   # regenera exactamente la división del cuaderno 01
│   └── check_setup.py       # verifica el entorno; crea un modelo de prueba para desarrollar
├── space/                # e) app de Gradio para Hugging Face Spaces → Thomas
├── models/               # .pth entrenado y .pte exportados
├── reports/              # métricas, figuras y benchmarks de cada tarea
├── docs/                 # diagrama y material de la presentación
└── TAREAS.md             # reparto de trabajo, criterios de terminado y fechas
```

`src/gestify` es la única fuente del orden de las clases y del preprocesamiento. La evaluación, la exportación y el Space lo importan de ahí para que los tres den el mismo resultado.

## Cómo reproducir

Todo corre en Google Colab con GPU T4 (el entrenamiento tarda unos 28 minutos).

```bash
git clone https://github.com/Jugranada/gestify-vision.git
cd gestify-vision
pip install -r requirements.txt
python scripts/check_setup.py --no-pretrained   # verifica el entorno
python scripts/prepare_dataset.py               # descarga HaGRID (~3,8 GB) y crea gestify_dataset/
```

1. **Entrenamiento:** `notebooks/01_datos_y_entrenamiento.ipynb` → `models/gestify_mobilenetv2.pth`.
2. **Evaluación en test:** `notebooks/02_evaluacion_test.ipynb` → `reports/test/`.
3. **Exportación:** `notebooks/03_exportacion_executorch.ipynb` → `models/*.pte` y `reports/executorch/`. Requiere `executorch==1.6.0`, que instala `torch==2.15.0`: en Colab hay que reiniciar la sesión después de instalarlo.
4. **Demo:** carpeta `space/` (ver [TAREAS.md](TAREAS.md)).

## Equipo

| Integrante | Responsabilidad principal |
| --- | --- |
| Juan Esteban Granada Cardona | f) Repositorio, datos y reproducibilidad; coordinación |
| Julian David Morales Pineda | c) Evaluación en test y b) justificación; integra la presentación |
| Mariana Zuluaga Yepes | d) Exportación con ExecuTorch y benchmark |
| Thomas Pedrahita Jaramillo | e) Hugging Face Space |

Detalle, fechas y criterios de terminado en [TAREAS.md](TAREAS.md).

## Créditos

Datos: HaGRID — Alexander Kapitanov, Andrey Makhlyarchuk y Karina Kvanchiani ([hukenovs/hagrid](https://github.com/hukenovs/hagrid)); versión de clasificación publicada por `cj-mills` en Hugging Face. Licencia CC BY-SA 4.0.
