# Artefactos de modelo

Los pesos se versionan en este repositorio (pesan menos de 10 MB cada uno), para que la evaluación, la exportación y la interfaz en Colab los tengan con solo clonar.

| Archivo | Lo genera | Tarea | Estado |
|---|---|---|---|
| `gestify_mobilenetv2.pth` | Cuaderno 01, celda 61 (state dict de la época con mejor Macro F1 en Valid) | GV-07 | Pendiente: copia de la corrida por recuperar o regenerar |
| `config.json`, `training_history.csv` | Cuaderno 01, celda 61 | GV-07 | Pendiente |
| `gestify_mobilenetv2.pte` | Cuaderno 03, FP32 + XNNPACK (contrato v1) | GV-11 | Pendiente |
| `gestify_mobilenetv2_int8.pte` | Cuaderno 03, INT8 + XNNPACK (opcional) | GV-11 | Pendiente |

Al subir el `.pth`, registrar su SHA-256 en `model.checkpoint_sha256` de [`configs/config.json`](../configs/config.json) (`sha256sum models/gestify_mobilenetv2.pth`) y la época seleccionada en `model.selected_epoch`. Cada `.pte` lleva su propio SHA-256 en el reporte de benchmark.

`modelo_de_prueba.pth` (de `python scripts/check_setup.py --make-placeholder`) es solo para desarrollar y no se sube.
