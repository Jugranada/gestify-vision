# Contratos de integración v1

Estos contratos fijan órdenes, nombres y unidades de los traspasos. Los cambios se revisan con el productor y el consumidor antes de integrarlos.

| Contrato | Productor | Consumidores |
|---|---|---|
| [Configuración](config.schema.json) | Equipo | Datos, entrenamiento, evaluación, exportación e interfaz |
| [Manifiesto](dataset.schema.json) | Datos y evaluación | Entrenamiento, exportación e interfaz |
| [Predicción](prediction.schema.json) | Exportación e interfaz | Interfaz, pruebas y evidencia de demo |
| [Evaluación](evaluation.schema.json) | Datos y evaluación | Equipo y presentación |
| [Benchmark](benchmark.schema.json) | Exportación | Equipo y presentación |

## Configuración

La fuente es [configs/config.json](../../configs/config.json). `classes` está indexado por `id` de 0 a 11 y conserva el `hagrid_label_id` original para la adquisición. `dataset.revision` identifica la revisión de reconstrucción fijada para este repositorio. La corrida archivada no especificó revisión en `load_dataset`; la correspondencia exacta se verificará con el manifiesto. `model.checkpoint_sha256` es el SHA-256 de `models/gestify_mobilenetv2.pth` de la ejecución `20261206T172210_329513Z`.

## Dataset

Manifiesto JSON en `data/manifests/hagrid.json`, con dataset, revisión y split de origen. Cada muestra tiene ID único, índice de origen, clase, split y ruta relativa a la raíz de trabajo. `rgb_sha256` corresponde al digest de `str(image.size).encode() + image.tobytes()` después de convertir a RGB, igual que en el notebook. Se comprueban unicidad y orden, y que los hashes no se repitan entre particiones. Las imágenes de Test deben poder localizarse todas por ID.

## Modelo

Cada imagen se convierte a RGB, se redimensiona bilinealmente a 224 × 224, se escala a [0, 1] y se normaliza con la media y desviación de la configuración. Las imágenes en orden CHW forman un lote NCHW. La entrada de exportación es `[1, 3, 224, 224]` Float32 y su salida es `[1, 12]` logits. Los logits conservan el orden fijo hasta aplicar softmax en la capa de inferencia.

`gestify_mobilenetv2.pth` contiene el state dict verificado seleccionado por Valid Macro F1. Se fija su SHA-256 y se entrega junto con la configuración y el historial. `gestify_mobilenetv2.pte` deriva de ese checkpoint, con FP32 y XNNPACK, y lleva su propio hash y reporte de paridad.

## Predicción

`class_id`, `class_name` y `gesture_name` identifican la clase de mayor probabilidad. `probabilities` es una lista ordenada de 12 valores [0, 1], cuya suma es aproximadamente 1. `confidence` equivale a la probabilidad de `class_id`. `inference_time_ms` se mide en milisegundos durante la ejecución del modelo.

La clase `no_gesture` da `recognized: false`, el mensaje «Gesto no reconocido» y el motivo `no_gesture`. Si la configuración marca el umbral como validado, una confianza inferior en un gesto de comunicación da el motivo `low_confidence`. En la ejecución actual el umbral de 0,70 está pendiente de validación y la interfaz lo usa como aviso visual. El mensaje conserva la clase predicha en ese caso.

## Evaluación

Reporte JSON de Test con revisión, firma del PTH, número de muestras, Test Loss y métricas [0, 1]. Orden por ID en `per_class` y matriz de confusión con fila real y columna predicha. La suma de la matriz y de los soportes debe coincidir con el número de muestras. `predictions_path` apunta a CSV con `sample_id`, `true_id`, `predicted_id` y `confidence`, de modo que puedan obtenerse aciertos y errores verificables.

## Benchmarking

Dos runtimes sobre CPU, misma entrada [1, 3, 224, 224] Float32, hilos comparables, calentamiento y repeticiones registrados. `file_size_bytes` es tamaño de archivo, `peak_rss_bytes` es pico de RAM y las latencias se guardan en milisegundos. Separar `model_load_ms` de las inferencias medidas.

Registrar coincidencia de top-1, diferencia absoluta máxima de logits, variación real en porcentaje y speedup adimensional. Las reducciones negativas son válidas cuando el exportado consume más RAM, ocupa más espacio o tarda más. El método de memoria debe describir procesos y ventana de medición.
