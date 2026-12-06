# Exportación y benchmarking

**Estado**. El `.pte`, la paridad y las mediciones están pendientes. GV-10 permite un ensayo de desarrollo con un modelo provisional identificado como tal.

Conservar el entrenamiento en su entorno. En un entorno CPU separado, comprobar la compatibilidad de Python, PyTorch, torchvision y ExecuTorch, reconstruir MobileNetV2 con 12 salidas, cargar el checkpoint y activar modo evaluación. Exportar una entrada Float32 `[1, 3, 224, 224]` mediante `torch.export`, representación Edge y delegación XNNPACK. La salida del artefacto debe ser `[1, 12]` logits. Cargar el `.pte` con ExecuTorch Runtime y verificar clase, diferencias de logits y backend empleado.

Comparar los dos runtimes con el mismo CPU, entradas preprocesadas, batch 1 y hilos documentados. Separar carga e inferencia, incluir calentamiento y repeticiones, y medir el pico de RAM de procesos independientes con el mismo procedimiento. Registrar tamaño de archivo por separado. Excluir red, interfaz y lectura de imágenes de la latencia del modelo.

Calcular reducción porcentual como `(original - exportado) / original × 100` cuando el valor original sea distinto de cero. El speedup es `latencia PyTorch / latencia ExecuTorch`. Registrar medias, medianas, desviación estándar y cualquier variación desfavorable. [Contrato de benchmarking](../contracts/v1/README.md#benchmarking)

## Prueba de desarrollo (3 de diciembre)

Con un modelo provisional de la misma arquitectura (MobileNetV2, 12 salidas, pesos de prueba), en un entorno CPU de 2 núcleos separado del entrenamiento, se comprobó la cadena completa: `torch.export` → `to_edge_transform_and_lower` con `XnnpackPartitioner` → `.pte` → `executorch.runtime`. La salida fue `[1, 12]` y la diferencia máxima de logits frente a PyTorch, 2,4e-7, con la misma clase predicha.

| Formato | Tamaño | Latencia mediana (batch 1, 30 repeticiones) |
|---|---|---|
| PyTorch `.pth` | 9,20 MB | 13,7 ms |
| ExecuTorch `.pte` FP32 + XNNPACK | 8,93 MB | 3,4 ms |
| ExecuTorch `.pte` INT8 + XNNPACK | 2,49 MB | 2,8 ms |

Versiones: `torch` 2.15.0, `torchvision` 0.29.2, `executorch` 1.6.0 (ver [requirements/export.txt](../requirements/export.txt)). `executorch` 1.6.0 exige exactamente `torch==2.15.0`: en Colab hay que instalarlo y reiniciar la sesión antes de exportar. Son evidencia de desarrollo; la tabla definitiva se mide con el checkpoint real (GV-11 y GV-12).

## Versión INT8 (opcional)

En FP32 el archivo apenas baja un 3 %, así que la reducción de memoria que pide el punto 7 de la presentación se ve mejor con una cuantización INT8 posterior al entrenamiento (`XNNPACKQuantizer` + `prepare_pt2e`/`convert_pt2e`), calibrada con imágenes de **Valid**. El contrato v1 fija el `.pte` principal en FP32 (`models/gestify_mobilenetv2.pte`); la versión INT8 se guarda aparte (`models/gestify_mobilenetv2_int8.pte`) y se reporta en un segundo archivo con el mismo esquema de benchmark, junto con su Macro F1 en Test para mostrar que no pierde exactitud.

Archivos previstos: `results/metrics/benchmark.json` (FP32) y, si se hace, `results/metrics/benchmark_int8.json`. Las llamadas verificadas están en el [cuaderno 03](../notebooks/03_exportacion_executorch.ipynb).
