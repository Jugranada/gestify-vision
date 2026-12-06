# Matriz de trazabilidad

Responsables por definir: se asignan por frente después de revisar el cuaderno de Colab actualizado ([TASKS](../TASKS.md)).

| ID | Tareas | Frente | Archivo o módulo | Entregable | Criterio de aceptación | Evidencia actual | Estado |
|---|---|---|---|---|---|---|---|
| R-A | GV-02, GV-07, GV-08, GV-09 | Entrenamiento | `notebooks/01_datos_y_entrenamiento.ipynb`, `src/gestify/model.py`, `models/` | Entrenamiento y curvas | Checkpoint accesible, selección por Valid Macro F1 y gráficas Train/Valid | [Línea base y curvas](../results/README.md) | En revisión, `.pth` pendiente de verificar |
| R-B | GV-02, GV-08 | Entrenamiento | `docs/ARQUITECTURA.md` | Justificación | Decisión de arquitectura, loss y métrica conectada con la tarea | [Arquitectura](ARQUITECTURA.md) y [Colab](../notebooks/01_datos_y_entrenamiento.ipynb) | Verificada en la línea base; falta la tabla comparativa |
| R-C | GV-04, GV-05, GV-06 | Datos y evaluación | `scripts/prepare_dataset.py`, `data/manifests/`, `notebooks/02_evaluacion_test.ipynb`, `results/` | Reporte en Test | Evaluar las 1.200 imágenes reservadas con checkpoint congelado y matriz de confusión | [Protocolo](EVALUACION.md) | Pendiente de ejecución |
| R-D | GV-10, GV-11, GV-12 | Exportación | `notebooks/03_exportacion_executorch.ipynb`, `models/` | Modelo ExecuTorch | Float32, XNNPACK y equivalencia con el `.pth`, más medidas comparables | [Procedimiento](EXPORTACION.md) | Entorno probado; exportación definitiva pendiente |
| R-E | GV-13, GV-14, GV-15 | Interfaz | Cuaderno de interfaz en Colab (por definir) | Demostración interactiva | La interfaz carga el `.pte` y predice una imagen real con su mensaje | [Diseño](INTERFAZ.md) | Pendiente |
| R-F | GV-03, GV-08, GV-09, GV-16, GV-18 | Todos | `README.md`, `scripts/`, `tests/` | GitHub reproducible | README, artefactos identificados y flujo verificable en GitHub | [Estructura](../README.md) | En revisión |
| R-G | GV-12, GV-17 | Todos | `docs/PRESENTACION.md` | Sustentación | Los ocho puntos del profesor, evidencia real y ensayo | [Estructura](PRESENTACION.md) | En desarrollo |
| R-V | GV-06, GV-14, GV-15, GV-17 | Datos y evaluación e interfaz, con el equipo | `data/manifests/`, interfaz en Colab | Predicción en vivo | Cualquier muestra de Test elegida al azar se procesa con ExecuTorch Runtime | [Flujo de demostración](PRESENTACION.md#demostración-y-conclusiones) | Pendiente |

Los hitos se controlan en [PLAN](../PLAN.md) y las ocho secciones obligatorias se desglosan en [PRESENTACION](PRESENTACION.md).
