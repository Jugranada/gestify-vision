# Arquitectura y entrenamiento

Se usa MobileNetV2 con pesos iniciales de ImageNet y ajuste fino completo. Su diseño ligero es apropiado para la comparación posterior de inferencia en CPU. La última capa lineal recibe 1280 características y produce 12 logits. El notebook registra **2.239.244 parámetros entrenables**.

CrossEntropyLoss compara los logits con el ID entero de la clase real. Macro F1 promedia el F1 de cada clase y se usa para seleccionar el checkpoint. Accuracy, Macro Accuracy y métricas por clase complementan el reporte. En la época 16 la pérdida de validación registrada fue 0,0646 y el Macro F1 fue 0,9796.

La [configuración](../configs/config.json) documenta el ajuste con Adam, tasa 0,0001, lote 32, 20 épocas y semilla 42. El [notebook original](../notebooks/01_datos_y_entrenamiento.ipynb) conserva el código y las curvas. La verificación y conservación del checkpoint se siguen en GV-07 a GV-09.
