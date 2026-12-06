# Evaluación final en Test

**Estado**. El Colab guarda validación y deja construido `test_loader`. El reporte de Test sigue pendiente.

1. Verificar el manifiesto de 1.200 imágenes y la firma del checkpoint recuperado.
2. Reconstruir MobileNetV2 con 12 salidas, cargar los pesos y ejecutar la evaluación en modo `eval`, sin actualización de gradientes.
3. Guardar pérdidas ponderadas por muestra, Accuracy, Macro Accuracy como promedio de recall por clase, Macro F1, precisión, recall, F1 y soporte por clase.
4. Generar la matriz de confusión con filas reales y columnas predichas, y compartir una tabla de predicciones por ID junto con ejemplos de aciertos y errores.
5. Ajustar el umbral únicamente en validación o calibración independiente. Documentar por separado el rechazo por `no_gesture` y por baja confianza, con ejemplos adicionales claramente identificados.

Archivos previstos en `results/metrics/test_report.json`, `results/predictions/test_predictions.csv` y `results/figures/test_confusion_matrix.png`. [Contrato de evaluación](../contracts/v1/README.md#evaluación)
