# Evaluación final en Test

**Estado:** completada por Mariana en el [cuaderno 01](../notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb), apartados 10 a 13, ejecución `20261206T172210_329513Z`.

## Protocolo aplicado

1. Se restauran los pesos de la época con mejor Macro F1 de validación (época 18) y se evalúa en modo `eval`, sin gradientes ni augmentation.
2. El `DataLoader` de test mantiene el orden (comprobado con un `assert`) y recorre las 1.200 imágenes reservadas, que no participaron en el entrenamiento ni en la selección.
3. Se calculan pérdida, Accuracy, Balanced Accuracy (promedio del recall por clase), Macro F1, y Precision, Recall, F1 y soporte por clase.
4. Matriz de confusión en cantidades y normalizada por clase real (filas = real, columnas = predicha), análisis de la clase `no_gesture` y ejemplos de aciertos y errores elegidos con semilla fija.
5. Todo se respalda en Drive junto con el manifiesto y las predicciones por imagen.

## Resultados

| Métrica | Test |
|---|---|
| Accuracy | 0,9742 (1.169 de 1.200) |
| Macro F1 | 0,9743 |
| Balanced Accuracy | 0,9742 |
| Pérdida | 0,0907 |

El Macro F1 de test queda 0,70 puntos por debajo del de validación (0,9813). Las clases más débiles son `three` (F1 0,927), `peace` (0,954) y `four` (0,955); las confusiones más frecuentes son peace→three (5), three↔four (4 y 4) y call→like (4). `no_gesture` reconoce sus 100 imágenes y 4 gestos válidos caen en esa clase.

Archivos en este repositorio: [test_summary.json](../results/metrics/test_summary.json), [reporte por clase](../results/metrics/test_classification_report.csv) y figuras de la [matriz](../results/figures/test_confusion_matrix.png), la [matriz normalizada](../results/figures/test_confusion_matrix_normalizada.png), [aciertos](../results/figures/test_correctas.png) y [errores](../results/figures/test_incorrectas.png). Los CSV originales ([`classification_report.csv`](../results/metrics/originales/classification_report.csv), [`confusion_matrix.csv`](../results/metrics/originales/confusion_matrix.csv), [`test_predictions.csv`](../results/metrics/originales/test_predictions.csv)) están en [`results/metrics/originales/`](../results/metrics/originales/).

Limitación: HaGRID no trae el identificador de la persona, así que una misma persona puede aparecer en train y test; el resultado vale por imagen, no por persona.
