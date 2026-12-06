# Tareas de Gestify Vision

Registro actualizado al 6 de diciembre de 2026. Cada fila tiene un alcance verificable. [Criterios del profesor](docs/REQUERIMIENTOS_PROFESOR.md) y [trazabilidad](docs/MATRIZ_TRAZABILIDAD.md).

**Responsables por definir:** el reparto se decide después de revisar el cuaderno de Colab actualizado. Las tareas están agrupadas en cuatro frentes para asignar uno por integrante.

| ID | Requerimiento | Frente | Responsable | Tarea | Dependencias | Esfuerzo estimado | Criterio de aceptación | Estado | Evidencia o archivo |
|---|---|---|---|---|---|---|---|---|---|
| GV-01 | R-A, R-C | Datos y evaluación | — | Revisar los conteos y el código de partición del Colab | — | 0 h | Confirmar los conteos archivados y el alcance del hash exacto | Verificada | [Dataset](docs/DATASET.md) |
| GV-02 | R-A, R-B | Entrenamiento | — | Verificar las curvas, la época seleccionada y la justificación | — | 0 h | Localizar las curvas y el máximo de Macro F1 de Valid en la salida guardada | Verificada | [Curvas y métricas](results/README.md) |
| GV-03 | R-F | Todos | — | Preparar la base: configuración, contratos, pruebas ligeras y código compartido | GV-01, GV-02 | 0 h | Estructura versionable y suite ligera ejecutada con resultado registrado | Verificada | [Pruebas](tests/) |
| GV-04 | R-A, R-C | Datos y evaluación | Por definir | Generar y verificar el manifiesto de HaGRID con `scripts/prepare_dataset.py` | GV-01 | 2 h | Revisión fijada, 12.000 IDs con reparto 8.400/2.400/1.200, 12 clases, cero duplicados exactos y prueba del manifiesto pasando | Pendiente | [Protocolo](data/README.md) |
| GV-05 | R-C | Datos y evaluación | Por definir | Evaluar el checkpoint sobre Test y analizar predicciones | GV-04, GV-07 | 4 h | 1.200 predicciones identificables, métricas globales y por clase, matriz, aciertos y errores reales | Bloqueada | [Cuaderno 02](notebooks/02_evaluacion_test.ipynb) · [Protocolo](docs/EVALUACION.md) |
| GV-06 | R-C, R-E, R-V | Datos y evaluación | Por definir | Preparar el catálogo de Test y verificar la regla de rechazo | GV-04 | 2 h | Cada ID de Test se puede localizar y el umbral se comprueba en Valid o en calibración aparte | Pendiente | [Manifiesto](data/README.md) |
| GV-07 | R-A, R-C, R-D | Entrenamiento | Por definir | Recuperar o regenerar el checkpoint elegido en Valid y subirlo a `models/` | GV-02 | 4 h | `.pth` en el repo con SHA-256 en `configs/config.json`, carga estricta, orden de 12 clases y trazabilidad a la época seleccionada | Pendiente | [Artefactos](models/README.md) |
| GV-08 | R-A, R-B, R-F | Entrenamiento | Por definir | Consolidar modelo, entrenamiento y justificación de arquitectura, loss y métrica | GV-02 | 3 h | Tabla comparativa de arquitecturas, equivalencia de la configuración con la línea base y curvas enlazadas | Pendiente | [Arquitectura](docs/ARQUITECTURA.md) |
| GV-09 | R-A, R-F | Entrenamiento | Por definir | Documentar versiones y probar el flujo básico | GV-04, GV-08 | 2 h | `scripts/check_setup.py` con el `.pth` real y versiones registradas | Bloqueada | [Plan](PLAN.md) |
| GV-10 | R-D | Exportación | Por definir | Validar compatibilidad CPU de ExecuTorch y XNNPACK | GV-02 | 1 h | Entorno independiente y carga e inferencia de prueba con salida de 12 logits | En revisión | [Exportación](docs/EXPORTACION.md#prueba-de-desarrollo-3-de-diciembre) |
| GV-11 | R-D, R-E | Exportación | Por definir | Exportar el modelo definitivo y comprobar paridad | GV-07, GV-10 | 4 h | `.pte` Float32 asociado al SHA-256 del `.pth`, inferencia real y reporte de correspondencia (INT8 opcional) | Bloqueada | [Cuaderno 03](notebooks/03_exportacion_executorch.ipynb) |
| GV-12 | R-D, R-G | Exportación | Por definir | Medir tamaño, RAM y latencia con ambos runtimes | GV-11 | 2 h | Tabla en el mismo CPU con batch 1, hilos, repeticiones, variación y speedup reales | Bloqueada | [Protocolo](docs/EXPORTACION.md) |
| GV-13 | R-E | Interfaz | Por definir | Preparar la interfaz de predicción en Colab con el contrato de predicción | GV-02 | 3 h | Carga de imagen, validación de entrada, mensajes y rechazo coherentes con un modelo de prueba | Pendiente | [Diseño](docs/INTERFAZ.md) |
| GV-14 | R-E | Interfaz | Por definir | Integrar el `.pte` definitivo en la interfaz y verificar inferencia real | GV-11, GV-13 | 2 h | La interfaz carga el `.pte` verificado desde el repo y ejecuta una inferencia real en Colab | Bloqueada | [Diseño](docs/INTERFAZ.md) |
| GV-15 | R-E, R-V | Interfaz | Por definir | Ensayar la selección aleatoria de Test en la interfaz | GV-05, GV-06, GV-14 | 2 h | Sesión de ensayo con IDs elegidos al azar y predicción real | Bloqueada | [Sustentación](docs/PRESENTACION.md) |
| GV-16 | R-F, R-V | Todos | Todos | Integrar por PR y validar reproducción y entrega | GV-05, GV-08, GV-09, GV-12, GV-15 | 2 h por persona | README y commit estable reproducibles, pruebas y traspasos verificados | Bloqueada | [Integración](docs/INTEGRACION_EQUIPO.md) |
| GV-17 | R-G, R-V | Todos | Todos | Cerrar presentación y ensayar la demo | GV-05, GV-12, GV-15 | 1 h por persona | Ocho puntos de la rúbrica cubiertos con mediciones reales y ensayo el 10 de diciembre | Bloqueada | [Presentación](docs/PRESENTACION.md) |
| GV-18 | R-F | Todos | — | Unificar los dos repositorios del grupo y retirar Hugging Face Spaces | GV-03 | 0 h | Un solo repositorio con configuración, contratos, pruebas, código compartido y plantillas | Completada | [README](README.md) |

**Estados admitidos.** Pendiente, En desarrollo, En revisión, Bloqueada, Completada y Verificada. Los enlaces a un protocolo indican dónde se incorporará evidencia. Las tareas verificadas citan la evidencia real y su alcance.

## Esfuerzo restante por frente

| Frente | Tareas | Frente individual | Integración y presentación | Total |
|---|---|---:|---:|---:|
| Datos y evaluación | GV-04, GV-05, GV-06 | 8 h | 3 h | 11 h |
| Entrenamiento | GV-07, GV-08, GV-09 | 9 h | 3 h | 12 h |
| Exportación | GV-10, GV-11, GV-12 | 7 h | 3 h | 10 h |
| Interfaz | GV-13, GV-14, GV-15 | 7 h | 3 h | 10 h |

Los tiempos son estimaciones de trabajo activo. Descargas, colas de GPU y procesamiento pueden afectar el calendario. [Cronograma](PLAN.md#cronograma)
