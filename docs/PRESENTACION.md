# Estructura de la sustentación

Universidad Nacional de Colombia, sede Manizales. Procesamiento Digital de Imágenes. Sustentación del **11 de diciembre de 2026**. Usar resultados de [la matriz de trazabilidad](MATRIZ_TRAZABILIDAD.md). Los responsables se asignan con los frentes ([TASKS](../TASKS.md)).

| Sección | Contenido obligatorio | Frente sugerido | Responsable | Evidencia |
|---|---|---|---|---|
| 1 | Planteamiento del problema y propósito de accesibilidad | Interfaz | Por definir | SPEC y ejemplo de mensaje |
| 2 | Justificación de clasificación multiclase de una imagen | Entrenamiento | Por definir | SPEC, contrato de entrada y logits |
| 3 | Dataset, origen, licencia, clases, balance, partición y limitaciones | Datos y evaluación | Por definir | DATASET y manifiesto |
| 4 | Justificación de MobileNetV2, ajuste fino, CrossEntropyLoss y Macro F1 | Entrenamiento | Por definir | ARQUITECTURA y cuaderno 01 |
| 5 | Curvas Train/Valid Loss y Train/Valid Macro F1 con mejor época | Entrenamiento | Por definir | Gráficas reales en `results/figures/` |
| 6 | Test Loss, Accuracy, Macro Accuracy, Macro F1, matriz y ejemplos | Datos y evaluación | Por definir | Reporte de Test pendiente |
| 7 | Tamaño, RAM y latencia de PyTorch frente a ExecuTorch, condiciones y variación | Exportación | Por definir | Benchmark pendiente |
| 8 | Repositorio GitHub, código reproducible y README | Todos | Todos | URL y commit de entrega |

## Demostración y conclusiones

Quien tenga el frente de interfaz abre el cuaderno de Colab, muestra cómo ubicar por ID cualquier imagen del manifiesto de Test y carga la que seleccione el profesor. La interfaz muestra gesto, confianza, mensaje, probabilidades y tiempo de inferencia de la ejecución real con el `.pte`.

Datos y evaluación explica el alcance por imagen y las limitaciones del dataset. Exportación pone las mediciones en contexto del CPU y las versiones utilizadas. El grupo discute errores observados, el uso académico y las conclusiones respaldadas por los resultados. Reservar el 10 de diciembre para ensayar el flujo completo en una sesión nueva de Colab.
