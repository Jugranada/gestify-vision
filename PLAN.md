# Plan de ejecución e integración

## Flujo técnico

```mermaid
flowchart TD
  A["HaGRID y manifiesto"] --> B["MobileNetV2 PyTorch"]
  B --> C["Métricas en Test"]
  B --> D["ExecuTorch Float32"]
  D --> E["Benchmark CPU"]
  D --> F["Interfaz Gradio en Colab (share=True)"]
```

El entrenamiento, la evaluación en test, la exportación y el benchmark ya están hechos (cuadernos [01](notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) y [02](notebooks/02_Gestify_ExecuTorch.ipynb), ejecución `20261206T172210_329513Z`). Falta:

- **Interfaz (Thomas):** adaptar el `app.py` de la guía «Parte 2» del profesor a Gestify, ejecutarlo en Colab con enlace público y probarlo con `gradio_client` ([docs/INTERFAZ.md](docs/INTERFAZ.md)).
- **Repositorio (Juan Esteban):** subir `.pth`, `.pte`, reportes originales y cerrar el README.
- **Presentación (Julian, con todos):** diseño e integración; cada quien prepara sus diapositivas ([docs/PRESENTACION.md](docs/PRESENTACION.md)).
- **Cierre del 02 (Mariana):** un solo análisis del benchmark y compartir la ejecución con el grupo.

## Cronograma

| Fecha de diciembre de 2026 | Hitos y salidas |
|---|---|
| **3 y 4** | Línea base verificada y revisión de avance con el profesor. |
| **6** | Cuadernos 01 y 02 completos (Mariana). Repositorios unificados. Reparto aprobado. |
| **Lun 7** | Mariana comparte la ejecución (GV-21) y unifica el análisis del 02 (GV-20). Juan Esteban sube los artefactos (GV-19). Thomas tiene una primera versión de la interfaz con el `.pte` (GV-13). Julian arma la estructura de la presentación (GV-22) y la tabla comparativa (GV-08). |
| **Mar 8** | Interfaz con selector de imágenes del test y prueba con `gradio_client` (GV-06, GV-14). Borradores de diapositivas. |
| **Mié 9** | Diapositivas listas (GV-23, GV-24, GV-25). README final (GV-19). Ensayo de la demo con 20 imágenes del test al azar (GV-15). |
| **Jue 10** | Presentación integrada y revisada. Ensayo general (GV-17). Video de respaldo de la demo (GV-26). |
| **Vie 11** | Entrega y sustentación del grupo. |

## Dependencias y riesgos

| Riesgo | Paso de resolución | Responsable |
|---|---|---|
| Los artefactos de la ejecución solo están en el Drive de Mariana | Resuelto el 8 de diciembre: `.pth`, `.pte`, reportes y manifiesto en el repo; `test.zip` en la Release v1.0 | Mariana y Juan Esteban |
| La interfaz preprocesa distinto que la evaluación (el `app.py` del profe usa `PIL.resize` + NumPy) | Usar exactamente la transformación de evaluación (`Resize((224, 224))` de torchvision + `ToTensor` + `Normalize`), como el cuaderno 02 | Thomas |
| Sesión de Colab desconectada o enlace de Gradio caído durante la sustentación | Llegar con la sesión abierta, probarla antes de entrar y tener el video de respaldo | Thomas |
| `executorch` 1.6.0 cambia la versión de PyTorch en Colab | Instalar todo al inicio y reiniciar la sesión una sola vez, como indica la guía del profe | Thomas |
| Cifras distintas del benchmark en la presentación (promedios frente a medianas) | Usar solo las medianas de la tabla 16.1 del cuaderno 02 | Mariana y Julian |
| HaGRID sin ID por participante | Declarar el alcance por imagen en la diapositiva del dataset | Julian |

Las dependencias operativas, esfuerzo y estados están en [TASKS](TASKS.md). La revisión por PR y los traspasos están en [INTEGRACION_EQUIPO](docs/INTEGRACION_EQUIPO.md).
