"""Gestify Vision — demo interactiva en Hugging Face Spaces (entregable e).

Responsable: Thomas · Rama: feat/space

Qué debe hacer la demo (lo que revisará el profesor en vivo):
  1. Recibir una foto subida o tomada con la cámara.
  2. Mostrar una imagen del TEST elegida al azar (o por clase) y su clase real.
  3. Predecir con el modelo exportado en ExecuTorch (.pte): top-3 con probabilidad + mensaje del gesto.

Estructura al desplegar (el Space es un repo aparte en Hugging Face):
  app.py, requirements.txt, README.md          <- esta carpeta
  gestify/                                     <- copia de src/gestify del repo (clases y preprocesamiento)
  gestify_mobilenetv2_int8.pte (o fp32)        <- de models/, entregado por Mariana
  imágenes de test                             <- según lo acordado con Juan Esteban (ver TAREAS.md)
"""
import random
from pathlib import Path

import gradio as gr
import torch

from gestify import CLASS_NAMES, GESTURE_MESSAGES, preprocess_image

HERE = Path(__file__).parent
PTE_PATH = HERE / "gestify_mobilenetv2_int8.pte"
PTH_PATH = HERE / "gestify_mobilenetv2.pth"   # respaldo si ExecuTorch no carga
TEST_DIR = HERE / "test"                      # test/<clase>/<indice>.jpg (TODO: confirmar origen)


class Predictor:
    """Envuelve el modelo: .pte con ExecuTorch si existe; si no, el .pth con PyTorch."""

    def __init__(self):
        self.backend = None
        # TODO (Thomas): cargar el .pte
        #   from executorch.runtime import Runtime
        #   self.method = Runtime.get().load_program(str(PTE_PATH)).load_method("forward")
        #   self.backend = "ExecuTorch"
        # y si falla, el respaldo en PyTorch:
        #   from gestify import load_model
        #   self.model = load_model(PTH_PATH); self.backend = "PyTorch"

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: (1, 3, 224, 224) -> logits (1, 12)."""
        # TODO (Thomas): self.method.execute([x])[0]  o  self.model(x) dentro de torch.no_grad()
        raise NotImplementedError


predictor = Predictor()


def predict(image):
    """Imagen PIL -> ({clase: probabilidad}, texto con el mensaje)."""
    if image is None:
        return {}, ""
    logits = predictor(preprocess_image(image))
    probs = logits.softmax(dim=1)[0]
    # TODO (Thomas): devolver las 3 clases más probables y el mensaje de la primera, p. ej.
    #   "**three** → Necesito agua (97,8 %) · backend: ExecuTorch · 3,1 ms"
    raise NotImplementedError


def random_test_image(class_name):
    """Devuelve (ruta de una imagen del test, texto con la clase real). 'Cualquiera' = al azar."""
    # TODO (Thomas): elegir con random.choice entre TEST_DIR/<clase>/*.jpg
    raise NotImplementedError


with gr.Blocks(title="Gestify Vision") as demo:
    gr.Markdown(
        "# Gestify Vision\n"
        "Reconocimiento de 11 gestos estáticos de la mano + `no_gesture` con MobileNetV2 exportado a ExecuTorch. "
        "Prototipo académico de accesibilidad (curso de Procesamiento Digital de Imágenes)."
    )
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="pil", sources=["upload", "webcam"], label="Imagen de la mano")
            with gr.Row():
                class_pick = gr.Dropdown(["Cualquiera"] + CLASS_NAMES, value="Cualquiera", label="Clase del test")
                random_btn = gr.Button("Imagen aleatoria del test")
            true_label = gr.Markdown()
            predict_btn = gr.Button("Predecir", variant="primary")
        with gr.Column():
            top3 = gr.Label(num_top_classes=3, label="Top-3")
            message = gr.Markdown()

    random_btn.click(random_test_image, inputs=class_pick, outputs=[image_in, true_label])
    predict_btn.click(predict, inputs=image_in, outputs=[top3, message])
    gr.Markdown("Mensajes: " + " · ".join(f"`{k}` → {v}" for k, v in GESTURE_MESSAGES.items()))

if __name__ == "__main__":
    demo.launch()
