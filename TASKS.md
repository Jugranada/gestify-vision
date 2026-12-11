# Tareas de Gestify Vision

Registro actualizado al 10 de diciembre de 2026. Cada fila tiene un alcance verificable. [Criterios del profesor](docs/REQUERIMIENTOS_PROFESOR.md) y [trazabilidad](docs/MATRIZ_TRAZABILIDAD.md).

**Reparto aprobado el 6 de diciembre.** Mariana hizo los cuadernos 01 y 02 (datos, entrenamiento, evaluación en test, exportación y benchmark). Lo que falta se reparte sobre todo entre Thomas, Julian y Juan Esteban.

| ID | Requerimiento | Frente | Responsable | Tarea | Dependencias | Esfuerzo estimado | Criterio de aceptación | Estado | Evidencia o archivo |
|---|---|---|---|---|---|---|---|---|---|
| GV-01 | R-A, R-C | Datos y evaluación | Mariana | Revisar los conteos y el código de partición | — | 0 h | Conteos 8.400/2.400/1.200 y alcance del hash exacto | Verificada | [Dataset](docs/DATASET.md) |
| GV-02 | R-A, R-B | Entrenamiento | Mariana | Entrenar, graficar curvas y seleccionar la época por Valid Macro F1 | — | 0 h | Curvas Train/Valid y mejor época (18) en las salidas | Verificada | [Curvas y métricas](results/README.md) |
| GV-03 | R-F | Todos | — | Preparar la base: configuración, contratos, pruebas ligeras y código compartido | GV-01, GV-02 | 0 h | Estructura versionable y suite ligera ejecutada | Verificada | [Pruebas](tests/) |
| GV-04 | R-A, R-C | Datos y evaluación | Mariana | Generar el manifiesto de la ejecución con SHA-256 por imagen | GV-01 | 0 h | 12.000 filas con split, clase, índice original, ruta y SHA-256 | Completada | [Cuaderno 01, §9.2](notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) |
| GV-05 | R-C | Datos y evaluación | Mariana | Evaluar el checkpoint sobre Test y analizar predicciones | GV-04, GV-07 | 0 h | Métricas globales y por clase, matriz, aciertos y errores reales | Completada | [Resultados de test](results/metrics/test_summary.json) |
| GV-06 | R-C, R-E, R-V | Interfaz | Thomas | Catálogo de Test en la interfaz y regla de rechazo | GV-21 | 1 h | Cualquier imagen del test se puede elegir y `no_gesture` muestra «Gesto no reconocido» | Completada | [Catálogo y rechazo](docs/INTERFAZ.md) (PR #3) |
| GV-07 | R-A, R-C, R-D | Entrenamiento | Mariana | Guardar el checkpoint elegido en Valid con su configuración e historial | GV-02 | 0 h | `.pth`, `config.json` e historial en la ejecución de Drive | Completada | [Cuaderno 01, §9](notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) |
| GV-08 | R-A, R-B, R-F | Entrenamiento | Julian | Reforzar la justificación de arquitectura, loss y métrica | GV-02 | 2 h | Tabla comparativa de arquitecturas candidatas (parámetros, MB, top-1 ImageNet) con fuente | Completada | [Arquitectura](docs/ARQUITECTURA.md) (PR #1) |
| GV-09 | R-A, R-F | Entrenamiento | Mariana | Registrar versiones del entrenamiento | GV-02 | 0 h | `training_versions.json` en la ejecución | Completada | [Cuaderno 01, §9.2](notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) |
| GV-10 | R-D | Exportación | Mariana | Validar compatibilidad CPU de ExecuTorch y XNNPACK | GV-02 | 0 h | Entorno independiente con salida de 12 logits | Completada | [Cuaderno 02, §14](notebooks/02_Gestify_ExecuTorch.ipynb) |
| GV-11 | R-D, R-E | Exportación | Mariana | Exportar el modelo definitivo y comprobar paridad | GV-07, GV-10 | 0 h | `.pte` FP32, misma predicción en el 100 % del test | Completada | [Paridad](results/metrics/executorch_parity.json) |
| GV-12 | R-D, R-G | Exportación | Mariana | Medir tamaño, RAM y latencia con ambos runtimes | GV-11 | 0 h | Procesos separados, mismo CPU, batch 1, repeticiones y reducción | Completada | [Benchmark](results/metrics/benchmark_summary.csv) |
| GV-13 | R-E | Interfaz | Thomas | Adaptar el `app.py` de Gradio de la guía del profesor a Gestify y correrlo en Colab | GV-21 | 4 h | Carga el `.pte`, mismo preprocesamiento que el test, top-3, mensaje y tiempo de inferencia | Completada | [Interfaz](app.py) (PR #3) y [cuaderno 03](notebooks/03_Gestify_Interfaz.ipynb) |
| GV-14 | R-E | Interfaz | Thomas | Lanzar con `share=True` y probar con `gradio_client` | GV-13 | 2 h | Enlace público funcionando y predicciones por API sobre imágenes del test | Completada | Enlace público abierto desde Colab y verificación por API en el [cuaderno 03](notebooks/03_Gestify_Interfaz.ipynb) |
| GV-15 | R-E, R-V | Interfaz | Thomas | Ensayar la selección aleatoria de Test en la interfaz | GV-06, GV-14 | 2 h | 20 imágenes del test elegidas al azar en una sesión nueva de Colab | Completada | 20 de 20 muestras al azar iguales al registro, en Colab ([cuaderno 03](notebooks/03_Gestify_Interfaz.ipynb)) |
| GV-16 | R-F, R-V | Todos | Juan Esteban | Integrar por PR y validar la reproducción | GV-19 | 2 h | README y commit estable reproducibles, pruebas pasando | Completada | [Integración](docs/INTEGRACION_EQUIPO.md) (PR #1 a #4 y cierre) |
| GV-17 | R-G, R-V | Todos | Todos | Ensayo general de la presentación y la demo | GV-15, GV-22 | 1 h por persona | Ocho puntos cubiertos con resultados reales; ensayo el 10 de diciembre | Pendiente | [Presentación](docs/PRESENTACION.md) |
| GV-18 | R-F | Todos | — | Unificar los dos repositorios del grupo y retirar Hugging Face Spaces | GV-03 | 0 h | Un solo repositorio con configuración, contratos, pruebas y código compartido | Completada | [README](README.md) |
| GV-19 | R-F | Repositorio | Juan Esteban | Subir al repo los artefactos de la ejecución y cerrar el README | GV-21 | 3 h | `.pth` y `.pte` en `models/` con SHA-256 en la configuración, reportes originales en `results/`, README con resultados finales | Completada | [Modelos](models/README.md) |
| GV-20 | R-D, R-G | Exportación | Mariana | Dejar un solo análisis del benchmark en el cuaderno 02 | GV-12 | 0,5 h | El análisis usa las medianas de la tabla 16.1 (3,56×, 71,9 %, 64,6 %) | Pendiente | [Cuaderno 02, §16](notebooks/02_Gestify_ExecuTorch.ipynb) |
| GV-21 | R-F, R-V | Datos y evaluación | Mariana | Compartir con el grupo el ZIP o la carpeta de Drive de la ejecución | GV-12 | 0,5 h | El grupo accede a `.pth`, `.pte`, manifiesto, reportes y `test.zip` de la ejecución `20261206T172210_329513Z` | Completada | [Modelos](models/README.md) y [Release v1.0](https://github.com/Jugranada/gestify-vision/releases/tag/v1.0) |
| GV-22 | R-G | Presentación | Julian | Diseñar e integrar la presentación (8 puntos + demo) | GV-08 | 4 h | Una sola presentación con estilo uniforme y los ocho puntos del profesor | Completada | [Presentación final](docs/Presentación_GestifyVision.pdf) |
| GV-23 | R-G | Presentación | Julian | Diapositivas 1 a 4: problema, tarea, dataset, arquitectura/loss/métricas | GV-08 | 3 h | Contenido basado en SPEC, DATASET y ARQUITECTURA | Completada | [Presentación final](docs/Presentación_GestifyVision.pdf) |
| GV-24 | R-G | Presentación | Juan Esteban | Diapositivas 5, 6 y 8: curvas, rendimiento en test y repositorio | GV-19 | 2 h | Figuras de `results/figures/` y números de `results/metrics/` | Completada | [Presentación final](docs/Presentación_GestifyVision.pdf), diapositivas 10 a 14 |
| GV-25 | R-G | Presentación | Mariana | Diapositiva 7 y revisión técnica de las diapositivas 4 a 7 | GV-20 | 2 h | Ganancia en memoria y tiempo con las medianas del benchmark; cifras revisadas | En desarrollo | [Presentación final](docs/Presentación_GestifyVision.pdf); falta la nota del gráfico de la diapositiva 13 |
| GV-26 | R-E, R-V | Interfaz | Thomas | Grabar un video de respaldo de la demo | GV-15 | 1 h | Video corto con predicciones reales sobre imágenes del test | Pendiente | [Interfaz](docs/INTERFAZ.md) |

**Estados admitidos.** Pendiente, En desarrollo, En revisión, Bloqueada, Completada y Verificada.

## Esfuerzo por integrante

| Integrante | Ya realizado | Pendiente | Esfuerzo pendiente |
|---|---|---|---|
| Mariana | Cuadernos 01 y 02: datos, entrenamiento, evaluación en test, exportación, paridad y benchmark (GV-01, 02, 04, 05, 07, 09 a 12); ZIP de la ejecución (GV-21); guía de gestos del cuaderno 03 y PDF de la presentación | GV-20, GV-25, ensayo | 2 h |
| Thomas | Interfaz, cuaderno 03 y memoria técnica en el README (GV-06, 13, 14, 15; PR #3 y #4) | GV-26, ensayo | 2 h |
| Julian | Justificación con tabla comparativa (GV-08); diseño e integración de la presentación (GV-22, 23) | Ensayo | 1 h |
| Juan Esteban | Repositorio, artefactos y Release v1.0 (GV-19); integración (GV-16); diapositivas 10 a 14 (GV-24) | Ensayo | 1 h |

Los tiempos son estimaciones de trabajo activo. [Cronograma](PLAN.md#cronograma)
