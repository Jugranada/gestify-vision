# Artefactos de modelo

Los pesos se versionan en este repositorio (menos de 10 MB cada uno), para que la interfaz en Colab los tenga con solo clonar.

Hoy están en la ejecución `20261206T172210_329513Z` del Drive de Mariana (`MyDrive/GestifyVision/runs/20261206T172210_329513Z/`). Mariana comparte el ZIP o la carpeta (GV-21) y Juan Esteban los sube aquí (GV-19).

| Archivo | Origen en la ejecución | Tamaño | Estado |
|---|---|---|---|
| `gestify_mobilenetv2.pth` | `gestify_mobilenetv2.pth` (época 18, cuaderno 01 §9) | 8,78 MiB | Pendiente de subir |
| `config.json`, `training_history.csv` | Misma carpeta (cuaderno 01 §9) | — | Pendiente de subir |
| `gestify_mobilenetv2.pte` | `export/gestify_mobilenetv2.pte` (FP32 + XNNPACK, cuaderno 02 §14.3) | 8.931.632 bytes | Pendiente de subir |

Al subir el `.pth`, registrar su SHA-256 en `model.checkpoint_sha256` de [`configs/config.json`](../configs/config.json) (`sha256sum models/gestify_mobilenetv2.pth`). El `test.zip` con las 1.200 imágenes de test se queda en Drive (lo usa la interfaz); si pesa menos de 100 MB también puede adjuntarse a una Release de GitHub.

`modelo_de_prueba.pth` (de `python scripts/check_setup.py --make-placeholder`) es solo para desarrollar y no se sube.
