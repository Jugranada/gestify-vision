# Resultados

Ejecución definitiva `20261206T172210_329513Z` (6 de diciembre de 2026), hecha por Mariana en los cuadernos [01](../notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) y [02](../notebooks/02_Gestify_ExecuTorch.ipynb).

Las figuras son las salidas guardadas en los cuadernos (las pruebas comprueban que las curvas son idénticas byte a byte). Los archivos de `metrics/` transcriben esas salidas; donde el cuaderno muestra valores redondeados, se conservan así. Los CSV originales de la ejecución (con todos los decimales) están en Drive y se suben con GV-19.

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
