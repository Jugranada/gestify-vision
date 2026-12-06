# Tareas del proyecto final — Gestify Vision

**Entrega y sustentación: viernes 11 de diciembre de 2026.** Revisión de avance con el profesor: viernes 4 de diciembre.

Cada integrante es dueño de **un entregable completo**, de su carpeta y de sus diapositivas. Así cada quien avanza por su cuenta; lo único compartido es `src/gestify/`.

| Integrante | Entregable | Rama | Archivos propios | Diapositivas |
| --- | --- | --- | --- | --- |
| Juan Esteban | f) Repositorio, datos y reproducibilidad | `feat/datos` | `notebooks/01_*`, `scripts/`, `models/*.pth`, `README.md` | 1, 2, 3, 8 |
| Julian | c) Evaluación en test + b) justificación + integrar presentación | `feat/test` | `notebooks/02_evaluacion_test.ipynb`, `reports/test/` | 4, 5, 6 |
| Mariana | d) Exportación con ExecuTorch y benchmark | `feat/executorch` | `notebooks/03_exportacion_executorch.ipynb`, `models/*.pte`, `reports/executorch/` | 7 |
| Thomas | Interfaz de predicción en Colab | `feat/interfaz` | por definir | Demo en vivo |

## Fechas

| Fecha | Hito | Quién |
| --- | --- | --- |
| Vie 4 dic | Revisión de avance con el profesor | Todos |
| **Sáb 5 dic** | **`models/gestify_mobilenetv2.pth` en el repo** y test publicado (desbloquea al resto) | Juan Esteban |
| Lun 7 dic | Primeras versiones: evaluación, `.pte` e interfaz en Colab | Julian, Mariana, Thomas |
| Mié 9 dic | Resultados finales en el README; diapositivas individuales listas | Todos |
| Jue 10 dic | Presentación integrada; ensayo con imágenes del test al azar | Julian integra, todos ensayan |
| Vie 11 dic | Entrega y sustentación | Todos |

**Nadie espera a nadie para empezar.** Hasta que esté el `.pth` real, desarrolla con el modelo de prueba (misma arquitectura, capa final aleatoria):

```bash
python scripts/check_setup.py --make-placeholder   # crea models/modelo_de_prueba.pth
```

Cuando llegue el real solo cambias la ruta de los pesos y vuelves a correr.

---

## Juan Esteban — f) Repositorio, datos y reproducibilidad

- [ ] Confirmar si alguien guardó `gestify_mobilenetv2.pth` fuera de Colab. Si no existe, reentrenar con el cuaderno 01 (~28 min en T4).
- [ ] Al reentrenar, aplicar dos ajustes al cuaderno 01: borrar `gestify_dataset/` antes de guardar imágenes (celda 14) y fijar `revision=` del dataset en `load_dataset`. Anotar el commit del dataset en el README.
- [ ] Subir a `models/`: `gestify_mobilenetv2.pth`, `config.json` y `training_history.csv` (los guarda la celda 61).
- [ ] Dejar las 1.200 imágenes de test accesibles para la evaluación y la interfaz en Colab (forma por acordar con Thomas).
- [ ] Mantener el README: tabla de resultados y cómo reproducir.
- [ ] Revisar y fusionar los Pull Requests de los demás.
- Diapositivas: 1 Planteamiento del problema · 2 Justificación de la tarea · 3 Base de datos · 8 Repositorio.

## Julian — c) Evaluación en test y b) justificación

Plantilla: [`notebooks/02_evaluacion_test.ipynb`](notebooks/02_evaluacion_test.ipynb).

- [ ] Predicciones sobre las 1.200 imágenes de test con el mejor modelo.
- [ ] Accuracy, Macro F1 y macro accuracy → `reports/test/metrics_test.json`.
- [ ] Precisión, recall y F1 por clase → `reports/test/metrics_por_clase.csv`.
- [ ] Matriz de confusión normalizada → `reports/test/confusion_matrix.png`.
- [ ] Errores más confiados → `reports/test/errores.png`, y análisis de qué gestos se confunden.
- [ ] Comparar test con validación (Macro F1 0,9796).
- [ ] b) Tabla comparativa de arquitecturas candidatas (parámetros, MB, top-1 ImageNet) y justificación de loss y métrica.
- [ ] Integrar la presentación final (jueves 10).
- Diapositivas: 4 Arquitectura, loss y métricas · 5 Curvas de entrenamiento · 6 Rendimiento en test.

## Mariana — d) Exportación con ExecuTorch

Plantilla: [`notebooks/03_exportacion_executorch.ipynb`](notebooks/03_exportacion_executorch.ipynb) (incluye las llamadas ya verificadas).

- [ ] Exportar FP32 con XNNPACK → `models/gestify_mobilenetv2_fp32.pte`.
- [ ] Cuantizar a INT8, calibrando con imágenes de **valid** → `models/gestify_mobilenetv2_int8.pte`.
- [ ] Verificar que las predicciones coinciden con PyTorch.
- [ ] Medir para PyTorch, FP32 e INT8: tamaño (MB), RAM pico (MB), latencia mediana y p90 (ms).
- [ ] Macro F1 en test de cada formato (la cuantización no debe bajar el rendimiento de forma notable).
- [ ] `reports/executorch/benchmark.json` y una gráfica para la diapositiva.
- [ ] Entregar a Thomas el modelo exportado que usará la interfaz.
- Diapositiva: 7 Ganancia en memoria y tiempo de inferencia.

Prueba previa (3 dic, pesos de prueba, CPU de 2 núcleos): `.pth` 9,20 MB y 13,7 ms → `.pte` FP32 8,93 MB y 3,4 ms → `.pte` INT8 2,49 MB y 2,8 ms. En FP32 casi no baja el tamaño; la ganancia de memoria viene de INT8.

## Thomas — Interfaz de predicción en Colab

Hugging Face Spaces queda fuera del proyecto: la demo se hace directamente en Google Colab. El detalle de esta tarea se define al revisar el cuaderno actualizado.

Lo que debe permitir, por lo que pidió el profesor (predicción en vivo sobre una muestra del test elegida al azar):

- [ ] Cargar el modelo entrenado (o el exportado con ExecuTorch).
- [ ] Mostrar una imagen del test elegida al azar (o por clase) junto con su clase real.
- [ ] Predecir: top-3 con probabilidades y el mensaje del gesto.
- [ ] Permitir también subir una foto propia.
- [ ] Probar con 20 imágenes del test al azar antes del jueves 10.
- Diapositiva: demo en vivo.

---

## Presentación (g)

Cada quien hace sus diapositivas en la presentación compartida; Julian integra el jueves 10.

| # | Punto que exige el profesor | Responsable |
| --- | --- | --- |
| 1 | Planteamiento del problema | Juan Esteban |
| 2 | Justificación de la tarea de visión | Juan Esteban |
| 3 | Base de datos | Juan Esteban |
| 4 | Arquitectura, loss y métricas | Julian |
| 5 | Curvas durante el entrenamiento | Julian |
| 6 | Rendimiento en datos de evaluación | Julian |
| 7 | Ganancia en memoria y tiempo con ExecuTorch | Mariana |
| 8 | Repositorio de GitHub | Juan Esteban |
| — | Demo en vivo (interfaz en Colab) | Thomas |

## Cómo trabajar en el repo

```bash
git clone https://github.com/Jugranada/gestify-vision.git
cd gestify-vision
git checkout -b feat/test          # tu rama (ver tabla de arriba)
# ... trabajas en tus archivos ...
git add notebooks/02_evaluacion_test.ipynb reports/test/
git commit -m "Evaluación en test: métricas y matriz de confusión"
git push -u origin feat/test       # luego abre un Pull Request hacia main
```

Reglas:

- No cambies el orden de `CLASS_NAMES` ni el preprocesamiento en `src/gestify/`; si hace falta, avisa al grupo primero.
- Toca solo tus archivos. Si necesitas algo de otra carpeta, pídeselo a su responsable.
- Antes de subir un cuaderno a Colab → GitHub: *Archivo → Guardar una copia en GitHub*, o descárgalo y súbelo a tu rama.
- No subas `gestify_dataset/` (está en `.gitignore`).
