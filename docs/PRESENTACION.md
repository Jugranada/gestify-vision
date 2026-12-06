# Estructura de la sustentación

Universidad Nacional de Colombia, sede Manizales. Procesamiento Digital de Imágenes. Sustentación del **11 de diciembre de 2026**. Julian diseña e integra la presentación (GV-22); cada responsable prepara sus diapositivas y Mariana revisa las cifras técnicas (GV-25).

| Sección | Contenido obligatorio | Responsable | Fuente |
|---|---|---|---|
| 1 | Planteamiento del problema y propósito de accesibilidad | Julian | [SPEC](../SPEC.md), tabla de gestos y mensajes |
| 2 | Justificación de la clasificación multiclase | Julian | [SPEC](../SPEC.md), cuaderno 01 (introducción) |
| 3 | Dataset: origen, licencia, 12 clases, balance 1.000 por clase, partición 70/20/10, limitación sin ID de persona | Julian | [DATASET](DATASET.md), [distribución](../results/figures/distribucion_clases.png) |
| 4 | MobileNetV2, ajuste fino completo, CrossEntropyLoss y Macro F1, con tabla comparativa de arquitecturas | Julian | [ARQUITECTURA](ARQUITECTURA.md) |
| 5 | Curvas Train/Valid Loss y Train/Valid Macro F1, mejor época 18 | Juan Esteban | [results/figures](../results/figures/) |
| 6 | Test: Accuracy 0,9742, Macro F1 0,9743, métricas por clase, matriz de confusión y ejemplos | Juan Esteban | [EVALUACION](EVALUACION.md) |
| 7 | Ganancia con ExecuTorch: latencia 27,79 → 7,80 ms (3,56×), RAM incremental 48,25 → 17,08 MiB (−64,6 %), tamaño −3,0 %, paridad 100 % | Mariana | [EXPORTACION](EXPORTACION.md) |
| 8 | Repositorio GitHub, código reproducible y README | Juan Esteban | [README](../README.md) |
| — | Demo en vivo | Thomas | [INTERFAZ](INTERFAZ.md) |

## Demostración y conclusiones

Thomas abre la interfaz de Gradio en Colab (enlace público), deja que el profesor elija una imagen del test (al azar o por clase) y muestra gesto, mensaje, confianza, top-3 y tiempo de inferencia de la ejecución real con el `.pte`. Si el enlace falla, se usa el video de respaldo.

Mariana explica el alcance por imagen y las limitaciones del dataset y de `no_gesture`. El grupo discute los errores observados (peace/three/four, call/like) y el uso académico. Reservar el 10 de diciembre para el ensayo completo en una sesión nueva de Colab.
