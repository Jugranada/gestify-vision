# Dataset y preprocesamiento

HaGRID Classification 512p contiene 153.735 imágenes y 19 clases publicadas en el split de origen `train`. El [cuaderno 01](../notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) selecciona las 12 categorías aprobadas, 1.000 imágenes por clase, sin reemplazo y con semilla 42.

| Partición del proyecto | Imágenes por clase | Total | Uso |
|---|---:|---:|---|
| Train | 700 | 8.400 | Aprendizaje y transformaciones aleatorias |
| Valid | 200 | 2.400 | Selección y calibración |
| Test | 100 | 1.200 | Reporte final y muestra de sustentación |

El notebook usa un hash SHA-256 de dimensiones y píxeles RGB para detectar duplicados exactos antes de guardar JPEG. La lista exacta de muestras quedó en el manifiesto de la ejecución (`dataset_manifest.csv`, apartado 9.2 del cuaderno 01), con split, clase, índice original, ruta y SHA-256 de cada JPEG; ver [datos](../data/README.md). La adaptación de HaGRID expone imagen y etiqueta. La independencia por persona requiere datos adicionales con identificadores de participantes.

El preprocesamiento determinista convierte a RGB, redimensiona a 224 × 224, escala a [0, 1] y aplica la media y desviación de ImageNet especificadas en [la configuración](../configs/config.json). Las transformaciones aleatorias se limitan a entrenamiento. La interfaz debe usar exactamente la transformación determinista de evaluación ([INTERFAZ](INTERFAZ.md)).

Se reconoce a Christian Mills por esta adaptación y a los autores de HaGRID por la base original. [Ficha y licencia CC BY-SA 4.0](https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k)
