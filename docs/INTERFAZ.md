# Interfaz de predicción en Colab

**Estado.** Pendiente. Reemplaza al Hugging Face Space del enunciado: la demostración se hace directamente en Google Colab. El detalle de la tarea se define al revisar el cuaderno de Colab actualizado.

## Qué debe hacer

1. Clonar el repositorio en Colab e importar `src/gestify` para usar el mismo orden de clases, mensajes y preprocesamiento que el entrenamiento.
2. Cargar el `.pte` de `models/` con ExecuTorch Runtime. El `.pth` sirve de respaldo si ExecuTorch falla.
3. Recibir una imagen de dos formas:
   - subida por el usuario (o tomada con la cámara, si el entorno lo permite);
   - una imagen del Test elegida por ID o al azar, mostrando también su clase real.
4. Aplicar el preprocesamiento de inferencia (`gestify.preprocess_image`: RGB, 224 × 224, normalización de ImageNet) y ejecutar el modelo.
5. Mostrar gesto, mensaje, confianza, probabilidades (al menos el top-3) y tiempo de inferencia del modelo.

## Regla de rechazo

Según el [contrato de predicción](../contracts/v1/README.md#predicción), se muestra «Gesto no reconocido» cuando la clase predicha es `no_gesture` o cuando la confianza queda por debajo del umbral de `configs/config.json` (0,70, pendiente de validar en Valid). `rejection_reason` distingue los dos casos. Una entrada inválida (archivo que no es imagen) debe dar un mensaje claro.

## Herramienta

Por definir con el cuaderno actualizado: por ejemplo, widgets de Colab (`ipywidgets`) o Gradio ejecutado dentro de la propia sesión de Colab. En cualquier caso, la inferencia debe funcionar en CPU, para no depender de que haya GPU el día de la sustentación.

## Verificación

- Probar con un modelo provisional (`python scripts/check_setup.py --make-placeholder`) mientras llega el definitivo.
- Con el `.pte` real: 20 imágenes de Test al azar, en una sesión nueva de Colab, antes del 10 de diciembre.
- Grabar un video corto de respaldo de la demo.
