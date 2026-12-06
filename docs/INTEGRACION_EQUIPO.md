# Integración del equipo

Cada integrante trabaja en su rama, creada desde `main`, y abre un Pull Request directo a `main`. Juan Esteban revisa y fusiona; `main` debe quedar siempre con las pruebas ligeras pasando.

| Rama | Responsable | Trabajo |
|---|---|---|
| `feat/interfaz` | Thomas | Cuaderno o carpeta de la app de Gradio en Colab (GV-06, GV-13, GV-14) |
| `feat/artefactos` | Juan Esteban | `.pth`, `.pte`, reportes originales y README final (GV-19) |
| `feat/benchmark` | Mariana | Cuaderno 02 con un solo análisis del benchmark (GV-20) |
| `feat/justificacion` | Julian | Tabla comparativa en `docs/ARQUITECTURA.md` (GV-08) |

La presentación se trabaja en un archivo compartido del grupo; al final se sube una copia en PDF a `docs/`.

## Traspasos que habilitan trabajo

| Productor | Entrega | Consumidor | Verificación |
|---|---|---|---|
| Mariana | ZIP o carpeta de Drive de la ejecución (`.pth`, `.pte`, manifiesto, reportes, `test.zip`) | Juan Esteban y Thomas | Mismo `RUN_ID` (`20261206T172210_329513Z`) y SHA-256 del manifiesto |
| Juan Esteban | `.pth` y `.pte` en `models/`, SHA-256 en `configs/config.json` | Thomas | El `.pte` del repo carga en ExecuTorch Runtime y da 12 logits |
| Thomas | Enlace de la interfaz y respaldo de la app en Drive | Todo el grupo | Predicción real sobre una imagen del test elegida al azar |
| Todos | Diapositivas | Julian | Una sola presentación con los ocho puntos |

## Cómo trabajar en el repositorio

```bash
git clone https://github.com/Jugranada/gestify-vision.git
cd gestify-vision
git checkout -b feat/interfaz                # tu rama
# ... trabajas en tus archivos ...
python -m pip install -r requirements/development.txt
python -m unittest discover -s tests -v      # pruebas ligeras, antes de subir
git add <tus archivos>
git commit -m "GV-13: app de Gradio para Gestify"
git push -u origin feat/interfaz             # luego abre el Pull Request hacia main
```

Desde Colab también se puede guardar un cuaderno con *Archivo → Guardar una copia en GitHub*, eligiendo tu rama.

## Reglas

- No cambiar el orden de las clases, el preprocesamiento ni `configs/config.json` sin acordarlo con el grupo.
- Tocar solo los archivos de tu tarea. Si hace falta algo de otra carpeta, pedirlo a su responsable.
- Los pesos (`.pth` y `.pte`) van en `models/`; las imágenes del dataset no se suben.
- Sin `force push` ni commits a nombre de otra persona.
- Cada PR enlaza los IDs de [TASKS](../TASKS.md) y las pruebas ejecutadas.
