# Especificación de Gestify Vision

## Problema y objetivo

Una persona con dificultades del habla o movilidad reducida que conserva control voluntario de las manos puede necesitar una vía sencilla para comunicar un estado o una solicitud. Gestify Vision identifica gestos estáticos de una imagen y muestra un mensaje predefinido. Se evaluará con un conjunto Test reservado y se demostrará con inferencia real en una interfaz de predicción en Google Colab.

## Requisitos funcionales

| ID | Requisito | Aceptación |
|---|---|---|
| RF-01 | Clasificación multiclase | Una imagen RGB produce 12 logits en el orden fijo de [la configuración](configs/config.json). |
| RF-02 | Identificación de gesto y mensaje | Cada predicción muestra gesto, mensaje, confianza y probabilidades. `no_gesture` muestra «Gesto no reconocido». Una confianza baja genera un aviso mientras el umbral esté pendiente de validación. |
| RF-03 | Entrada interactiva | La interfaz acepta imágenes en la demo y habilita webcam cuando el entorno lo permita. Una entrada inválida recibe un mensaje claro. |
| RF-04 | Evaluación cuantitativa | Se restaura el checkpoint elegido en Valid y se reportan sobre Test pérdida, Accuracy, Macro Accuracy, Macro F1, métricas por clase y matriz de confusión. |
| RF-05 | Exportación y comparación | El `.pte` Float32 procede del mismo checkpoint, ejecuta con ExecuTorch Runtime y tiene evidencia de paridad, latencia, RAM y tamaño frente al original. |
| RF-06 | Sustentación | El profesor elige cualquier muestra de Test. La interfaz en Colab la procesa con el `.pte` y devuelve una predicción real. |

## Requisitos no funcionales

- Reproducción. Registrar versión de datos, selección de imágenes, artefactos, semilla, dependencias y condiciones de inferencia.
- Integridad experimental. Mantener Test fuera del aprendizaje, selección del modelo y ajuste del umbral. Registrar las pruebas fallidas y los resultados reales.
- Mantenibilidad. Una configuración compartida, código común en `src/gestify` y una interfaz de predicción en Colab, con contratos versionados y pruebas ligeras.
- Accesibilidad. Presentar gesto, mensaje y estado de rechazo con texto legible. La carga de imágenes cubre el flujo principal de la demo.

## Historias y límites

Como usuario puedo cargar una imagen de una mano y leer el mensaje reconocido. Como evaluador puedo elegir una imagen de Test y reproducir su predicción. Como integrante puedo trabajar con entradas y salidas definidas mientras los demás completan sus componentes.

El alcance es académico y cubre once gestos estáticos de comunicación y la clase `no_gesture`. La interpretación de lengua de señas, validación clínica, emergencia, video continuo y síntesis de voz quedan fuera de esta entrega.

El subconjunto usado de HaGRID permite agrupar por imagen y verificar hashes exactos. El alcance de las conclusiones se limita a la partición medida. La confianza de softmax es un puntaje del modelo y el rechazo se verifica experimentalmente.

Los siete entregables y el contenido mínimo de la presentación se detallan en [la rúbrica](docs/REQUERIMIENTOS_PROFESOR.md) y [su matriz de trazabilidad](docs/MATRIZ_TRAZABILIDAD.md).
