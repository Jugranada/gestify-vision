# Requerimientos del profesor

Registro de las instrucciones compartidas por el equipo para el proyecto final de Procesamiento Digital de Imágenes. Entrega y sustentación el viernes 11 de diciembre de 2026.

## Objetivo y equipo

Resolver un problema real mediante visión por computador con una tarea de clasificación de imágenes, segmentación semántica o detección de objetos. Gestify Vision eligió clasificación multiclase. El grupo tiene un máximo de cuatro estudiantes y está conformado por Mariana, Juan Esteban, Julian y Thomas.

## Entregables

| ID | Requerimiento |
|---|---|
| R-A | Modelo entrenado con curvas Train Loss vs. Valid Loss y Train Metric vs. Valid Metric. |
| R-B | Justificación de la arquitectura, la función de pérdida y la métrica escogidas. |
| R-C | Reporte de rendimiento en datos de evaluación. |
| R-D | Modelo exportado con ExecuTorch. |
| R-E | Demostración interactiva de predicciones. El enunciado pide un Hugging Face Space; como publicar un Space de Gradio gratuito ahora exige suscripción PRO (error 402), la guía corregida del profesor lo reemplaza por el mismo `app.py` de Gradio ejecutado en Colab con enlace público (`share=True`). |
| R-F | Repositorio GitHub reproducible con README. |
| R-G | Presentación final. |

La presentación debe cubrir el planteamiento del problema, la justificación de la tarea, el dataset, la arquitectura, la pérdida y las métricas, las curvas, el rendimiento de evaluación, la comparación de memoria y latencia frente al modelo original y el repositorio GitHub.

## Evaluación en vivo

El profesor seleccionará al azar una muestra de Test. El equipo debe mantener disponible e identificable cualquier imagen de ese conjunto y ejecutar la inferencia real en la interfaz de Colab mediante el modelo exportado con ExecuTorch. El protocolo conserva Test independiente de las decisiones de entrenamiento.

El cierre se verifica con [la matriz de trazabilidad](MATRIZ_TRAZABILIDAD.md).
