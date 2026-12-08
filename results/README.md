# Resultados

Ejecución definitiva `20261206T172210_329513Z` (6 de diciembre de 2026), hecha por Mariana en los cuadernos [01](../notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) y [02](../notebooks/02_Gestify_ExecuTorch.ipynb).

Las figuras son las salidas guardadas en los cuadernos (las pruebas comprueban que las curvas son idénticas byte a byte). Los archivos de `metrics/` transcriben esas salidas; donde el cuaderno muestra valores redondeados, se conservan así. Los archivos originales de la ejecución, con todos los decimales, están en [`metrics/originales/`](metrics/originales/) (ver abajo).

## Entrenamiento (mejor época 18)

- [Train Loss vs. Valid Loss](figures/train_valid_loss.png) · [Train Macro F1 vs. Valid Macro F1](figures/train_valid_macro_f1.png) · [Train Accuracy vs. Valid Accuracy](figures/train_valid_accuracy.png)
- [Distribución de clases](figures/distribucion_clases.png)
- [Valores de la mejor época](metrics/validation_baseline.json): Valid Macro F1 0,9813, Valid Loss 0,0605.

## Test (1.200 imágenes)

- [Resumen](metrics/test_summary.json): Accuracy 0,9742, Macro F1 0,9743, pérdida 0,0907.
- [Reporte por clase](metrics/test_classification_report.csv)
- [Matriz de confusión](figures/test_confusion_matrix.png) · [normalizada](figures/test_confusion_matrix_normalizada.png)
- [Predicciones correctas](figures/test_correctas.png) · [incorrectas](figures/test_incorrectas.png)

## ExecuTorch

- [Paridad](metrics/executorch_parity.json): misma predicción en el 100 % del test.
- [Corridas del benchmark](metrics/benchmark_runs.csv) y [resumen con medianas](metrics/benchmark_summary.csv): latencia 27,79 → 7,80 ms, RAM incremental 48,25 → 17,08 MiB.
- Gráficas: [tamaño](figures/benchmark_tamano.png), [latencia](figures/benchmark_latencia.png), [RSS pico](figures/benchmark_rss_pico.png), [RSS incremental](figures/benchmark_rss_incremental.png).

## Archivos originales de la ejecución

Copiados sin cambios del ZIP de respaldo del cuaderno 02 (§16.3), con todos los decimales:

| Archivo | Origen | Contenido |
|---|---|---|
| [`test_summary.json`](metrics/originales/test_summary.json) | `evaluation/` (cuaderno 01 §13) | Pérdida, Accuracy, Balanced Accuracy y Macro F1 en test; mejor época |
| [`classification_report.csv`](metrics/originales/classification_report.csv) | `evaluation/` | Precision, Recall y F1 por clase |
| [`confusion_matrix.csv`](metrics/originales/confusion_matrix.csv) | `evaluation/` | Matriz de confusión en cantidades |
| [`test_predictions.csv`](metrics/originales/test_predictions.csv) | `evaluation/` | Ruta, clase real, clase predicha y confianza de cada una de las 1.200 imágenes |
| [`test_comparison.csv`](metrics/originales/test_comparison.csv) | `export/` (cuaderno 02 §15.1) | Accuracy y Macro F1 de PyTorch FP32 y ExecuTorch FP32 |
| [`prediction_comparison.csv`](metrics/originales/prediction_comparison.csv) | `export/` | Predicción de PyTorch y de ExecuTorch por imagen y diferencia máxima de logits |
| [`benchmark_runs.csv`](metrics/originales/benchmark_runs.csv) | `export/` (cuaderno 02 §16) | Las seis corridas del benchmark |
| [`benchmark_summary.csv`](metrics/originales/benchmark_summary.csv) | `export/` | Medianas y reducciones |

El manifiesto de las 12.000 imágenes está en [`data/manifests/dataset_manifest.csv`](../data/manifests/dataset_manifest.csv) y los pesos en [`models/`](../models/README.md).

## Repetir el benchmark

[`benchmark/benchmark.py`](benchmark/benchmark.py) es el script que escribió y ejecutó el cuaderno 02 (§16), y [`benchmark/benchmark_input.pt`](benchmark/benchmark_input.pt) la imagen de entrada que usó. Mide un modelo por proceso, fijado a un núcleo de CPU, con 30 iteraciones de calentamiento y 100 medidas. Necesita `torch`, `torchvision`, `executorch` 1.6.0 y `psutil`:

```bash
mkdir -p /tmp/bench
cp models/gestify_mobilenetv2.pth models/gestify_mobilenetv2.pte results/benchmark/benchmark_input.pt /tmp/bench/
cp models/training_config.json /tmp/bench/config.json
python results/benchmark/benchmark.py PyTorch /tmp/bench
python results/benchmark/benchmark.py ExecuTorch /tmp/bench
```

Los valores absolutos dependen del procesador; la comparación vale entre corridas en la misma máquina.
