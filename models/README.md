# Artefactos de modelo

Pesos y metadatos de la ejecución definitiva `20261206T172210_329513Z` (6 de diciembre de 2026), copiados sin cambios del ZIP de respaldo que generó el cuaderno 02 (§16.3). Se versionan aquí (menos de 10 MB cada uno) para que la interfaz en Colab los tenga con solo clonar el repositorio.

| Archivo | Origen en la ejecución | Tamaño | Qué es |
|---|---|---|---|
| `gestify_mobilenetv2.pth` | `gestify_mobilenetv2.pth` (cuaderno 01 §9) | 9.205.451 bytes | `state_dict` de MobileNetV2 con 12 salidas, época 18 (mayor Valid Macro F1) |
| `gestify_mobilenetv2.pte` | `export/gestify_mobilenetv2.pte` (cuaderno 02 §14.3) | 8.931.632 bytes | Programa ExecuTorch FP32 + XNNPACK; entrada `[1, 3, 224, 224]`, salida 12 logits |
| `training_config.json` | `config.json` (cuaderno 01 §9) | — | Clases, mensajes, hiperparámetros, mejor época y Valid Macro F1 tal como los guardó el entrenamiento. La configuración canónica del repositorio es [`configs/config.json`](../configs/config.json) |
| `training_history.csv` | `training_history.csv` | — | Pérdida, Accuracy, Macro Accuracy y Macro F1 de train y valid por época (20 filas) |
| `training_versions.json` | `training_versions.json` | — | Versiones del entorno de entrenamiento (torch 2.14.1, torchvision 0.29.1…) |
| `export_metadata.json` | `export/export_metadata.json` | — | Versiones de la exportación (torch 2.15.0, ExecuTorch 1.6.0), paridad top-1 y diferencia máxima de logits |

## Integridad

```bash
cd models && sha256sum -c SHA256SUMS
```

El SHA-256 del `.pth` también está en `model.checkpoint_sha256` de [`configs/config.json`](../configs/config.json), y las pruebas ligeras comprueban ambos.

## Verificación hecha al subirlos (8 de diciembre)

Con torch 2.15.0 y ExecuTorch 1.6.0 en CPU, sobre las 1.200 imágenes del `test.zip` de la misma ejecución y con la transformación de evaluación (`Resize((224, 224))` + `ToTensor` + `Normalize` de ImageNet):

- El `.pth` y el `.pte` reproducen las 1.200 predicciones guardadas en [`test_predictions.csv`](../results/metrics/originales/test_predictions.csv): 1.169 aciertos (Accuracy 0,9742).
- El `.pth` y el `.pte` coinciden entre sí en el 100 % de las imágenes, con diferencia máxima de logits de 4,22 × 10⁻⁵.
- La confianza en CPU coincide con la guardada en GPU (mediana de la diferencia 1,2 × 10⁻⁷), salvo `test/three/127351.jpg`, una imagen dudosa que pasa de 0,547 a 0,506 sin cambiar de clase.

## Cargar los modelos

```python
import torch
from torch import nn
from torchvision.models import mobilenet_v2

model = mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, 12)
model.load_state_dict(torch.load("models/gestify_mobilenetv2.pth", map_location="cpu", weights_only=True))
model.eval()
```

```python
from executorch.runtime import Runtime

method = Runtime.get().load_program("models/gestify_mobilenetv2.pte").load_method("forward")
logits = method.execute([x])[0]   # x: tensor float32 [1, 3, 224, 224] ya normalizado
```

El orden de las salidas es el de `classes` en [`configs/config.json`](../configs/config.json). Usar la misma transformación de evaluación; `gestify.preprocess_image` la aplica.

## Imágenes de test

El `test.zip` con las 1.200 imágenes de test (53 MB) no se versiona en el repositorio: está en la [Release v1.0](https://github.com/Jugranada/gestify-vision/releases/tag/v1.0), junto con la atribución y la licencia del dataset (CC BY-SA 4.0).

`modelo_de_prueba.pth` (de `python scripts/check_setup.py --make-placeholder`) es solo para desarrollar y no se sube.
