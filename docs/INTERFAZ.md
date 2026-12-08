# Interfaz de predicción en Colab

**Responsable:** Thomas · **Tareas:** GV-06, GV-13, GV-14, GV-15, GV-26 · **Estado:** pendiente.

Reemplaza al Hugging Face Space del enunciado. La guía corregida del profesor («Parte 2 · Despliegue de la Aplicación ExecuTorch con Gradio») explica el cambio: publicar un Space de Gradio en el hardware gratuito ahora devuelve `402 Payment Required` (exige suscripción PRO). La alternativa del profesor es ejecutar **el mismo `app.py` de Gradio en Colab** y exponerlo con un enlace público temporal (`share=True`), consumiendo además su API con `gradio_client`.

## Qué hacer, siguiendo la guía del profesor

1. **Instalar todo al inicio** (`requirements/interface.txt`: `gradio`, `gradio_client`, `executorch`…) y reiniciar la sesión una sola vez, porque `executorch` cambia la versión de PyTorch.
2. **Traer los artefactos** de la ejecución `20261206T172210_329513Z`: clonar el repo (trae `models/gestify_mobilenetv2.pte` y el `.pth`) y descargar el `test.zip` con las 1.200 imágenes del test desde la [Release v1.0](https://github.com/Jugranada/gestify-vision/releases/tag/v1.0):
   ```bash
   git clone https://github.com/Jugranada/gestify-vision.git
   wget -q https://github.com/Jugranada/gestify-vision/releases/download/v1.0/test.zip
   unzip -q test.zip -d gestify_test        # queda gestify_test/test/<clase>/<índice>.jpg
   ```
   Las predicciones esperadas de cada imagen están en [`results/metrics/originales/test_predictions.csv`](../results/metrics/originales/test_predictions.csv).
3. **Generar `app.py`** adaptando el del profesor a Gestify: solo la pestaña de clasificación, con `ExecuTorchRunner` cargando el `.pte` mediante `Runtime.get().load_program(...)`.
4. **Lanzar** con `demo.launch(share=True)` y comprobar el enlace `https://xxxx.gradio.live`.
5. **Probar la API** con `gradio_client` (`Client(app.demo.local_url)` y `client.predict(handle_file(...), api_name="/predict")`) sobre imágenes del test.
6. **Respaldar** la carpeta de la app en Drive, como la sección 5.3 de la guía, para relanzarla rápido el día de la sustentación.

## Qué debe mostrar

- Entrada: foto subida por el usuario y **selector de imágenes del test** (al azar o por clase/índice), que muestre también la clase real. El nombre de cada archivo del test es su índice original en HaGRID.
- Salida: gesto, mensaje (`configs/config.json`), probabilidades del top-3 y tiempo de inferencia del `.pte`.
- `no_gesture` muestra «Gesto no reconocido». El umbral de baja confianza (0,70 en la configuración) no se ha validado: si se usa, mostrarlo como aviso y decirlo en la presentación. Como referencia, en el test (no sirve para ajustarlo) 23 imágenes quedan por debajo de 0,70: 14 que el modelo acierta y 9 de sus 31 errores; los otros 22 errores tienen confianza ≥ 0,70. Rechazar con ese umbral descartaría más aciertos que errores.

## Preprocesamiento: no copiar el del profesor

El `app.py` del profesor redimensiona con `PIL.Image.resize` y normaliza con NumPy. Eso no reproduce la transformación con la que se evaluó el modelo (torchvision `Resize((224, 224))` + `ToTensor` + `Normalize` de ImageNet). En una prueba del 6 de diciembre, sobre la misma imagen, los dos tensores difieren en 0,015 de media y hasta 0,38, lo que puede cambiar predicciones dudosas en la demo. Usar exactamente la transformación del cuaderno 02 (o `gestify.preprocess_image` de este repo).

## Verificación antes de la sustentación

- 20 imágenes del test elegidas al azar, en una sesión nueva de Colab, con la predicción esperada según `results/` (GV-15).
- Probar el enlace público desde otro computador o celular.
- Grabar un video corto de respaldo (GV-26).
