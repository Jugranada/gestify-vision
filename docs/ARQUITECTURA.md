# Arquitectura y entrenamiento

Se usa MobileNetV2 con pesos iniciales de ImageNet y ajuste fino completo. Su diseño ligero es apropiado para la comparación posterior de inferencia en CPU. La última capa lineal recibe 1280 características y produce 12 logits. El notebook registra **2.239.244 parámetros entrenables**.

CrossEntropyLoss compara los logits con el ID entero de la clase real. Macro F1 promedia el F1 de cada clase y se usa para seleccionar el checkpoint. Accuracy, Macro Accuracy y métricas por clase complementan el reporte. En la ejecución definitiva (`20261206T172210_329513Z`) la mejor época fue la 18: pérdida de validación 0,0605 y Macro F1 de validación 0,9813, frente a 0,9917 en entrenamiento (brecha de 1,04 puntos). El entrenamiento duró 33,76 minutos en GPU.

La [configuración](../configs/config.json) documenta el ajuste con Adam, tasa 0,0001, lote 32, 20 épocas y semilla 42. El [cuaderno 01](../notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb) conserva el código, las curvas y la justificación (apartados 4 a 6).

**Pendiente (GV-08, Julian):** tabla comparativa de arquitecturas candidatas —por ejemplo MobileNetV2, MobileNetV3-Small, ResNet-18 y EfficientNet-B0— con parámetros, tamaño en MB y top-1 en ImageNet tomados de la documentación de torchvision (citar la fuente), y por qué Macro F1 aunque las clases estén balanceadas: pesa igual a cada gesto, así que una clase débil (hoy `three`, F1 0,927) no se esconde en el promedio.
