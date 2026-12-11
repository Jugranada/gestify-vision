# Estructura de la sustentación

Universidad Nacional de Colombia, sede Manizales. Procesamiento Digital de Imágenes. Sustentación del **11 de diciembre de 2026**. Presentación final de 16 diapositivas: [PDF](Presentación_GestifyVision.pdf). Julian diseñó e integró la presentación (GV-22) y Mariana revisó las cifras técnicas (GV-25).

Cada integrante expone un solo bloque, en este orden:

| Diapositivas | Contenido | Expone | Puntos del profesor | Fuente |
|---|---|---|---|---|
| 1–5 | Portada, planteamiento del problema, solución propuesta, tarea de visión (clasificación multiclase) y dataset | Mariana | 1, 2 y 3 | [SPEC](../SPEC.md), [DATASET](DATASET.md) |
| 6–9 | Categorías y mensajes, metodología, arquitectura MobileNetV2 y configuración del entrenamiento (CrossEntropyLoss, Adam, Macro F1) | Julian | 4 | [ARQUITECTURA](ARQUITECTURA.md) |
| 10–13 | Curvas Train/Valid (mejor época 18), evaluación en test (Accuracy 0,9742, Macro F1 0,9743, matriz de confusión), exportación con ExecuTorch (paridad 100 %) y optimización (latencia 27,79 → 7,80 ms, 3,56×; RAM incremental −64,6 %) | Juan Esteban | 5, 6 y 7 | [EVALUACION](EVALUACION.md), [EXPORTACION](EXPORTACION.md) |
| 14 | Aplicación interactiva y repositorio: primero el repositorio (Juan Esteban), luego la demo en vivo (Thomas) | Juan Esteban y Thomas | 8 y demo | [README](../README.md), [INTERFAZ](INTERFAZ.md) |
| 15–16 | Proyección y cierre, agradecimientos | Thomas | — | — |

## Demostración y conclusiones

Thomas abre la interfaz de Gradio desde el [cuaderno 03](../notebooks/03_Gestify_Interfaz.ipynb) (enlace público), deja que el profesor elija una imagen del test (al azar, por clase o por índice) y muestra gesto, mensaje, confianza, top-3 y tiempo de inferencia de la ejecución real con el `.pte`. El cuaderno se lanza unos 30 minutos antes en una sesión nueva de Colab. Si el enlace falla, se usa el video de respaldo.

Si el profesor elige una de las 31 imágenes que el modelo falla en test, la interfaz muestra la etiqueta real junto a la predicción; se explica con la matriz de confusión de la diapositiva 11 (peace/three/four, call/like). El grupo discute el alcance por imagen y las limitaciones del dataset y de `no_gesture`.
