# Matriz de trazabilidad

Estado al 10 de diciembre de 2026, con el reparto aprobado ([TASKS](../TASKS.md)).

| ID | Tareas | Responsable | Archivo o módulo | Entregable | Criterio de aceptación | Evidencia | Estado |
|---|---|---|---|---|---|---|---|
| R-A | GV-02, GV-07, GV-09, GV-19 | Mariana; subida al repo: Juan Esteban | `notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb`, `models/` | Entrenamiento y curvas | Checkpoint de la época 18 seleccionado por Valid Macro F1 y gráficas Train/Valid | [Curvas y métricas](../results/README.md) | Completado; `.pth` en `models/` |
| R-B | GV-02, GV-08 | Julian | `docs/ARQUITECTURA.md`, cuaderno 01 | Justificación | Arquitectura, loss y métrica conectadas con la tarea, más tabla comparativa | [Arquitectura](ARQUITECTURA.md) | Completado (PR #1) |
| R-C | GV-04, GV-05 | Mariana | Cuaderno 01 §10–13, `results/` | Reporte en Test | 1.200 imágenes reservadas, métricas globales y por clase, matriz de confusión | [Evaluación](EVALUACION.md) | Completado |
| R-D | GV-10, GV-11, GV-12, GV-20 | Mariana | `notebooks/02_Gestify_ExecuTorch.ipynb`, `models/` | Modelo ExecuTorch | FP32 + XNNPACK, paridad con el `.pth` y medidas comparables | [Exportación](EXPORTACION.md) | Completado; falta unificar el análisis |
| R-E | GV-06, GV-13, GV-14, GV-26 | Thomas | `app.py`, cuaderno 03 | Demostración interactiva | La interfaz carga el `.pte` y predice una imagen real con su mensaje | [Interfaz](INTERFAZ.md) | Completada: PR #3 y cuaderno 03 con enlace público desde Colab; falta el video de respaldo (GV-26) |
| R-F | GV-03, GV-16, GV-18, GV-19 | Juan Esteban | `README.md`, `models/`, `results/`, `tests/` | GitHub reproducible | README, artefactos identificados y flujo verificable | [README](../README.md) | Completado: artefactos, Release v1.0, interfaz, pruebas y README |
| R-G | GV-12, GV-17, GV-22 a GV-25 | Julian integra; todos | Presentación | Sustentación | Los ocho puntos del profesor con resultados reales | [Presentación](PRESENTACION.md) | Presentación final de 16 diapositivas en `docs/`; falta el ensayo general |
| R-V | GV-06, GV-15, GV-17, GV-21 | Thomas, con el equipo | Interfaz en Colab, `test.zip` de la ejecución | Predicción en vivo | Cualquier imagen del test elegida al azar se procesa con ExecuTorch Runtime | [Demostración](PRESENTACION.md#demostración-y-conclusiones) | 20 de 20 muestras al azar verificadas por la API en Colab (cuaderno 03) |

Los hitos están en [PLAN](../PLAN.md).
