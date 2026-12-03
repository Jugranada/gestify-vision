# Tareas del proyecto final — Gestify Vision

**Entrega y sustentación: viernes 11 de diciembre de 2026.** Revisión de avance con el profesor: viernes 4 de diciembre.

Cada integrante es dueño de **un entregable completo**, de su carpeta y de sus diapositivas. Así cada quien avanza por su cuenta; lo único compartido es `src/gestify/`.

| Integrante | Entregable | Rama | Archivos propios | Diapositivas |
| --- | --- | --- | --- | --- |
| Juan Esteban | f) Repositorio, datos y reproducibilidad | `feat/datos` | `notebooks/01_*`, `scripts/`, `models/*.pth`, `README.md` | 1, 2, 3, 8 |
| Julian | c) Evaluación en test + b) justificación + integrar presentación | `feat/test` | `notebooks/02_evaluacion_test.ipynb`, `reports/test/` | 4, 5, 6 |
| Mariana | d) Exportación con ExecuTorch y benchmark | `feat/executorch` | `notebooks/03_exportacion_executorch.ipynb`, `models/*.pte`, `reports/executorch/` | 7 |
| Thomas | e) Hugging Face Space con demo | `feat/space` | `space/` | Demo en vivo |

## Fechas

| Fecha | Hito | Quién |
| --- | --- | --- |
| Vie 4 dic | Revisión de avance con el profesor | Todos |
| **Sáb 5 dic** | **`models/gestify_mobilenetv2.pth` en el repo** y test publicado (desbloquea al resto) | Juan Esteban |
| Lun 7 dic | Primeras versiones: evaluación, `.pte` y Space desplegado | Julian, Mariana, Thomas |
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
- [ ] Publicar las 1.200 imágenes de test para la demo y la evaluación. Propuesta: un dataset en Hugging Face (`Jugranada/gestify-vision-test`, carpetas por clase). Acordar con Thomas cómo las lee el Space.
- [ ] Mantener el README: tabla de resultados, enlace del Space, cómo reproducir.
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
- [ ] Entregar a Thomas el `.pte` elegido para el Space.
- Diapositiva: 7 Ganancia en memoria y tiempo de inferencia.

Prueba previa (3 dic, pesos de prueba, CPU de 2 núcleos): `.pth` 9,20 MB y 13,7 ms → `.pte` FP32 8,93 MB y 3,4 ms → `.pte` INT8 2,49 MB y 2,8 ms. En FP32 casi no baja el tamaño; la ganancia de memoria viene de INT8.

## Thomas — e) Hugging Face Space

Plantilla: [`space/app.py`](space/app.py) (interfaz armada; faltan las partes marcadas `TODO`).

- [ ] Cargar el `.pte` con `executorch.runtime` y dejar el `.pth` como respaldo.
- [ ] `predict`: top-3 con probabilidades, mensaje del gesto, backend usado y tiempo de inferencia.
- [ ] Botón "Imagen aleatoria del test" (con filtro por clase) que muestre también la clase real.
- [ ] Desplegar en Hugging Face Spaces: crear el Space (SDK Gradio), copiar `space/*`, `src/gestify/` como `gestify/`, el `.pte` y el acceso a las imágenes de test.
- [ ] Probar con 20 imágenes del test al azar antes del jueves 10 y grabar un video corto de respaldo de la demo.
- [ ] Poner el enlace del Space en el README.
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
| — | Demo en vivo en el Space | Thomas |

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
