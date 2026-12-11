# Interfaz de predicción en Colab

**Responsable** Thomas Piedrahita Jaramillo.

La interfaz usa el modelo de la ejecución `20261206T172210_329513Z` en CPU. [`app.py`](../app.py) valida el SHA-256 del `.pte` y las 1.200 imágenes del test. La configuración compartida fija los nombres de clase, los mensajes y la transformación de evaluación. Se sigue la guía corregida de la Clase 12 con Gradio en Colab.

## Ejecutar en Colab

Abre el [cuaderno 03](../notebooks/03_Gestify_Interfaz.ipynb) en un entorno CPU nuevo y ejecuta sus celdas. El cuaderno recupera el repositorio, instala el entorno, verifica `test.zip` contra la [Release v1.0](https://github.com/Jugranada/gestify-vision/releases/tag/v1.0) y lanza Gradio con `share=True`. Además agrega a la interfaz una «Guía de gestos y mensajes» con una imagen de ejemplo del test por clase. La última celda compara 20 predicciones de la API con el registro original. El enlace público es temporal y depende de la sesión que aloja la app.

## Ejecutar en CPU local

Desde la raíz, instala las dependencias de interfaz en un entorno de Python 3.12 o 3.13. El primer comando usa las ruedas CPU de PyTorch. Descarga `test.zip` de la release y extráelo en `gestify_test/`, que debe contener la carpeta `test/`.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu
python -m pip install -r requirements/interface.txt
python app.py --test-dir gestify_test
```

La app imprime la URL local. Para verificar las predicciones mediante esa URL, ejecuta en otra terminal:

```bash
python scripts/verify_interface.py http://127.0.0.1:7860 --test-dir gestify_test
```

`/predict` acepta una imagen y `/predict_test` acepta una ruta del catálogo. En ambos, la última salida es el objeto del [contrato de predicción](../contracts/v1/prediction.schema.json). El reporte de [verificación local](../results/metrics/interface_validation.json) distingue la clase real de la predicción archivada. Una coincidencia verifica la reproducción de la predicción, incluidos los casos que el modelo clasificó mal.

## Sustentación

El profesor puede elegir cualquier muestra del catálogo buscando por clase o índice, o usar «Elegir al azar». Pulsa «Clasificar muestra» y compara la etiqueta real con el gesto predicho y su mensaje. El tiempo mostrado mide la ejecución del modelo, con la imagen ya preprocesada.

`no_gesture` muestra «Gesto no reconocido». Mientras `threshold_validated` siga en `false`, un resultado por debajo de 0,70 muestra un aviso de confianza baja y conserva el gesto y el mensaje predichos. El umbral queda reservado para calibración en validación.

La app y los endpoints se comprobaron en CPU local. Para cerrar el ensayo de sustentación queda ejecutar el cuaderno en Colab, comprobar el enlace público desde otro equipo y guardar el video de respaldo.
