# Datos y manifiestos

Fuente pública adaptada para clasificación: [cj-mills/hagrid-classification-512p-no-gesture-150k](https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k), licencia CC BY-SA 4.0.

La [revisión fijada](https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k/tree/70afa88ad4d25ce1402e76b6f6b10c00eb44e7fa) (`70afa88…`, en `configs/config.json`) contiene los ocho archivos Parquet cuyos nombres aparecen en la salida del cuaderno. Es la versión actual del dataset, sin cambios desde mayo de 2023. La corrida original consultó el dataset sin fijar revisión.

## Manifiesto de la ejecución definitiva

La ejecución `20261206T172210_329513Z` del [cuaderno 01](../notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) guardó `dataset_manifest.csv` (apartado 9.2): las 12.000 imágenes con split, clase, etiqueta, índice original, ruta y SHA-256 del JPEG, más `test.zip` con las 1.200 imágenes de test. El cuaderno 02 comprueba esos SHA-256 antes de exportar. Ese manifiesto es el oficial y está en [`manifests/dataset_manifest.csv`](manifests/dataset_manifest.csv). El `test.zip` está en la [Release v1.0](https://github.com/Jugranada/gestify-vision/releases/tag/v1.0); cada imagen se puede comprobar contra su SHA-256 del manifiesto.

## Regenerar las imágenes sin Drive (opcional)

```bash
pip install -r requirements/training.txt
python scripts/prepare_dataset.py                 # 12.000 imágenes en gestify_dataset/ + data/manifests/hagrid.json
python scripts/prepare_dataset.py --splits test   # solo guarda las 1.200 de Test (el manifiesto sigue completo)
```

El script reproduce los apartados 2.1 a 2.3 del [cuaderno 01](../notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb): mismas 12 clases y orden, 1.000 imágenes por clase con `np.random.default_rng(42)`, reparto 700/200/100 por clase, descarte de duplicados exactos por SHA-256 de los píxeles RGB y JPEG calidad 95. Se comprobó con una réplica sintética del dataset que produce los mismos archivos, byte a byte, que el cuaderno. La única diferencia es que borra `gestify_dataset/` antes de escribir, para no mezclar corridas.

## Verificación

1. Ejecutar `python -m unittest discover -s tests -v`: cuando existe `data/manifests/hagrid.json`, la prueba del manifiesto comprueba revisión, conteos 8.400/2.400/1.200, IDs, rutas y hashes únicos, y el orden de clases.
2. Comprobar que las 1.200 rutas de Test existen en la sesión donde se evalúa y donde corre la interfaz.
3. Subir el manifiesto (pesa poco) al repositorio; las imágenes no se suben (`gestify_dataset/` está en `.gitignore`).

Atribuir a cj-mills y a los autores de HaGRID y mantener CC BY-SA 4.0 si se redistribuyen muestras.
