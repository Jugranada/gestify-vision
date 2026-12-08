# Manifiestos de HaGRID

## `dataset_manifest.csv` (oficial)

Manifiesto de la ejecución definitiva `20261206T172210_329513Z`, guardado por el cuaderno 01 (§9.2) y copiado sin cambios. Tiene una fila por imagen (12.000) con estas columnas:

| Columna | Contenido |
|---|---|
| `split` | `train`, `valid` o `test` (8.400 / 2.400 / 1.200; 700 / 200 / 100 por clase) |
| `class_name`, `label` | Clase y su índice en el orden de [`configs/config.json`](../../configs/config.json) |
| `original_index` | Índice de la imagen en el dataset de origen; también es el nombre del archivo |
| `relative_path` | Ruta dentro de la carpeta del dataset, por ejemplo `test/like/28239.jpg` |
| `sha256` | SHA-256 del archivo JPEG |

No hay hashes ni índices repetidos entre conjuntos. Las 1.200 imágenes del `test.zip` de la [Release v1.0](https://github.com/Jugranada/gestify-vision/releases/tag/v1.0) tienen exactamente los SHA-256 de las filas `test`.

## `hagrid.json` (opcional)

Lo escribe `python scripts/prepare_dataset.py` al regenerar las imágenes sin Drive, con el contrato [`dataset.schema.json`](../../contracts/v1/dataset.schema.json). Usa el SHA-256 de los píxeles RGB (`rgb_sha256`), no el del JPEG. Las pruebas lo validan solo si existe. [Procedimiento de datos](../README.md)
