# Exportación y benchmarking

**Estado:** completada por Mariana en el [cuaderno 02](../notebooks/02_Gestify_ExecuTorch.ipynb), siguiendo la Clase 12 del profesor (FP32, sin cuantizar).

## Exportación

El cuaderno recupera la ejecución `20261206T172210_329513Z` desde Drive, comprueba el SHA-256 de las 1.200 imágenes de test contra el manifiesto, reconstruye MobileNetV2 con 12 salidas y carga el `.pth` en CPU. Luego sigue la cadena de la Clase 12: `torch.export` → `to_edge_transform_and_lower` con `XnnpackPartitioner` → `.to_executorch()` → `gestify_mobilenetv2.pte` (8.931.632 bytes). Versiones: Python 3.13.16, `torch` 2.15.0, `executorch` 1.6.0.

## Equivalencia

| Comprobación | Resultado |
|---|---|
| Una imagen: diferencia máxima de logits | 9,5e-6 (misma clase) |
| 1.200 imágenes de test: coincidencia de clase | 100 % |
| Diferencia máxima de logits en test | 4,2e-5 |
| Accuracy / Macro F1, PyTorch FP32 | 0,97417 / 0,97427 |
| Accuracy / Macro F1, ExecuTorch FP32 | 0,97417 / 0,97427 |

## Benchmark

Cada modelo corre en un proceso independiente, restringido a un núcleo y un hilo, con la misma entrada FP32 de batch 1, 30 calentamientos y 100 mediciones. Se repite 3 veces alternando el orden y se reporta la mediana de las tres. La RAM se mide como RSS del proceso: pico, y también el incremento sobre una línea base común (sin contar librerías). No incluye lectura de imágenes, preprocesamiento ni interfaz.

| Indicador | PyTorch | ExecuTorch | Reducción |
|---|---|---|---|
| Latencia mediana | 27,79 ms | 7,80 ms | 71,9 % (3,56× más rápido) |
| RAM incremental | 48,25 MiB | 17,08 MiB | 64,6 % |
| RAM pico del proceso | 923,85 MiB | 892,29 MiB | 3,4 % |
| Tamaño en disco | 8,78 MiB | 8,52 MiB | 3,0 % |

Reducción = (original − exportado) / original × 100. El tamaño casi no baja porque los pesos siguen en FP32; la ganancia de memoria está en la RAM que usa el modelo al ejecutarse. Los resultados valen para el CPU de Colab usado y pueden variar en otros equipos.

**Para la presentación, usar solo estas medianas.** El cuaderno tiene un primer análisis con promedios (3,64×, 72,5 %, 65,0 %); está bien calculado, pero mezclar las dos versiones confunde (GV-20).

Archivos: [paridad](../results/metrics/executorch_parity.json), [corridas](../results/metrics/benchmark_runs.csv), [resumen](../results/metrics/benchmark_summary.csv) y gráficas de [tamaño](../results/figures/benchmark_tamano.png), [latencia](../results/figures/benchmark_latencia.png), [RSS pico](../results/figures/benchmark_rss_pico.png) y [RSS incremental](../results/figures/benchmark_rss_incremental.png). El [`.pte`](../models/README.md) está en `models/`, el script [`benchmark.py`](../results/benchmark/benchmark.py) y su entrada en `results/benchmark/`, y los CSV originales en [`results/metrics/originales/`](../results/metrics/originales/).
