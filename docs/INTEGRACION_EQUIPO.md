# Integración del equipo

Cada integrante trabaja en una rama de su frente, creada desde `main`, y abre un Pull Request directo a `main`. Otra persona —idealmente quien consume lo que se entrega— revisa el PR antes de fusionarlo. `main` debe quedar siempre con las pruebas ligeras pasando.

| Rama | Frente | Primer trabajo |
|---|---|---|
| `feat/datos-evaluacion` | Datos y evaluación | GV-04, generar y validar el manifiesto |
| `feat/entrenamiento` | Entrenamiento | GV-07, recuperar o regenerar el checkpoint |
| `feat/exportacion` | Exportación | GV-10, comprobar el entorno de exportación CPU |
| `feat/interfaz` | Interfaz | GV-13, preparar la interfaz y la regla de rechazo |

## Traspasos que habilitan trabajo

| Productor | Entrega | Consumidor | Verificación |
|---|---|---|---|
| Datos y evaluación | Manifiesto Train/Valid/Test y acceso a las imágenes de Test por ID | Entrenamiento e interfaz | 12 clases en orden, conteo esperado, rutas resolubles, hashes y revisión |
| Entrenamiento | `.pth` en `models/`, SHA-256 en `configs/config.json` y metadatos de selección | Datos y evaluación, exportación | Firma SHA-256, época y carga estricta en MobileNetV2 con 12 salidas |
| Exportación | `.pte` en `models/` y resultado de paridad con el mismo checkpoint | Interfaz | Inferencia real Float32, XNNPACK documentado y clase equivalente en muestras de verificación |
| Interfaz | Cuaderno de interfaz en Colab | Todo el grupo | Cargar una muestra de Test por ID y ejecutar una predicción real |

## Cómo trabajar en el repositorio

```bash
git clone https://github.com/Jugranada/gestify-vision.git
cd gestify-vision
git checkout -b feat/datos-evaluacion        # la rama de tu frente
# ... trabajas en tus archivos ...
python -m pip install -r requirements/development.txt
python -m unittest discover -s tests -v      # pruebas ligeras, antes de subir
git add <tus archivos>
git commit -m "GV-04: manifiesto de HaGRID"
git push -u origin feat/datos-evaluacion     # luego abre el Pull Request hacia main
```

Desde Colab también se puede guardar un cuaderno con *Archivo → Guardar una copia en GitHub*, eligiendo la rama del frente.

## Reglas

- No cambiar el orden de las clases, el preprocesamiento ni `configs/config.json` sin acordarlo con el grupo: los consumen todos los frentes.
- Tocar solo los archivos del frente. Si hace falta algo de otra carpeta, pedirlo a su responsable.
- Los pesos (`.pth` y `.pte`) se suben a `models/`; el dataset (`gestify_dataset/`) no se sube.
- Sin `force push` ni commits a nombre de otra persona.
- Cada PR enlaza los IDs de [TASKS](../TASKS.md), las pruebas ejecutadas y los resultados en `results/`.

El 10 de diciembre se prueba la versión integrada con el checkpoint, el manifiesto, el `.pte` y la interfaz finales.
