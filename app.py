"""Interfaz de Gestify Vision para Colab o CPU local."""

import argparse
from pathlib import Path
from random import choice

import gradio as gr
from PIL import Image

from src.gestify.config import (
    ACCEPTANCE_THRESHOLD,
    CLASS_NAMES,
    GESTURE_NAMES,
    ROOT,
)
from src.gestify.catalog import load_test_catalog
from src.gestify.inference import ExecuTorchClassifier

CSS = """
.gradio-container { max-width: 1130px !important; margin-inline: auto !important; }
#gestify-header {
    padding: 24px clamp(20px, 4vw, 38px);
    background: linear-gradient(112deg, #15324b 0%, #115b63 100%);
    border-radius: 16px;
}
#gestify-header h1 { margin: 0 0 6px; color: #fff; font-size: clamp(1.8rem, 4vw, 2.65rem); }
#gestify-header p { color: #def2f2; margin: 0; }
#gestify-result textarea { font-weight: 600; }
"""

DEFAULT_TEST_DIR = ROOT / "gestify_test"


def percent(value):
    return f"{value:.1%}".replace(".", ",")


def render_prediction(result):
    scores = result["probabilities"]
    top_ids = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:3]
    top3 = {GESTURE_NAMES[CLASS_NAMES[i]]: scores[i] for i in top_ids}
    status = ""
    if result["rejection_reason"] == "low_confidence":
        status = "La confianza quedó por debajo del umbral de aceptación."
    elif result["recognized"] and result["confidence"] < ACCEPTANCE_THRESHOLD:
        status = f"Confianza baja frente al umbral provisional de {percent(ACCEPTANCE_THRESHOLD)}."
    return (
        f'{result["gesture_name"]} ({result["class_name"]})',
        result["message"],
        percent(result["confidence"]),
        f'{result["inference_time_ms"]:.2f} ms'.replace(".", ","),
        top3,
        status,
        result,
    )


def create_demo(test_dir=DEFAULT_TEST_DIR):
    """Construye Gradio con el catálogo oficial y un único runtime de inferencia."""
    catalog = load_test_catalog(test_dir)
    classifier = ExecuTorchClassifier()
    keys = list(catalog)
    choices = [
        (f"{GESTURE_NAMES[sample.class_name]} · {key}", key) for key, sample in catalog.items()
    ]

    def clear_result():
        return "", "", "", "", None, "", None

    def read_sample(key):
        if key not in catalog:
            raise gr.Error("Selecciona primero una imagen del conjunto de test.")
        sample = catalog[key]
        with Image.open(sample.path) as image:
            return image.convert("RGB"), f"{GESTURE_NAMES[sample.class_name]} ({sample.class_name})"

    def show_sample(key):
        if key is None:
            return None, "", *clear_result()
        image, label = read_sample(key)
        return image, label, *clear_result()

    def select_random():
        key = choice(keys)
        return key, *show_sample(key)

    def predict(image):
        if image is None:
            raise gr.Error("Carga o captura una imagen para reconocer el gesto.")
        return render_prediction(classifier.predict(image))

    def predict_test(key):
        image, _ = read_sample(key)
        return predict(image)

    with gr.Blocks(title="Gestify Vision", analytics_enabled=False) as demo:
        gr.Markdown("# Gestify Vision\nComunicación asistida mediante gestos estáticos",
                    elem_id="gestify-header")
        with gr.Row(equal_height=False):
            with gr.Column(min_width=340):
                with gr.Tabs():
                    with gr.Tab("Conjunto de prueba") as test_tab:
                        sample = gr.Dropdown(
                            choices=choices,
                            label=f"Muestra de test ({len(catalog):,} imágenes)".replace(",", "."),
                            info="Busca por clase o por índice, o elige una muestra al azar.",
                            filterable=True,
                        )
                        random_button = gr.Button("Elegir al azar")
                        preview = gr.Image(label="Imagen de test", interactive=False, height=300)
                        true_label = gr.Textbox(label="Etiqueta real", interactive=False)
                        test_button = gr.Button("Clasificar muestra", variant="primary")
                    with gr.Tab("Imagen propia") as upload_tab:
                        image = gr.Image(
                            label="Imagen del gesto",
                            sources=["upload", "webcam"],
                            type="pil",
                            height=350,
                        )
                        upload_button = gr.Button("Clasificar imagen", variant="primary")
            with gr.Column(min_width=300, elem_id="gestify-result"):
                gr.Markdown("## Resultado")
                gesture = gr.Textbox(label="Gesto predicho", interactive=False)
                message = gr.Textbox(label="Mensaje", interactive=False)
                with gr.Row():
                    confidence = gr.Textbox(label="Confianza", interactive=False)
                    elapsed = gr.Textbox(label="Tiempo del modelo", interactive=False)
                top3 = gr.Label(label="Tres clases más probables", num_top_classes=3)
                status = gr.Markdown()
                payload = gr.JSON(label="Predicción v1", visible=False)

        outputs = [gesture, message, confidence, elapsed, top3, status, payload]
        sample.input(show_sample, sample, [preview, true_label, *outputs],
                     api_visibility="private", queue=False)
        random_button.click(select_random, outputs=[sample, preview, true_label, *outputs],
                            api_visibility="private", queue=False)
        test_button.click(predict_test, sample, outputs, api_name="predict_test")
        upload_button.click(predict, image, outputs, api_name="predict")
        image.change(clear_result, outputs=outputs, api_visibility="private", queue=False)
        for tab in (test_tab, upload_tab):
            tab.select(clear_result, outputs=outputs, api_visibility="private", queue=False)
    return demo


def launch_demo(demo, *, share=False, prevent_thread_lock=False, server_port=None):
    return demo.launch(
        share=share,
        prevent_thread_lock=prevent_thread_lock,
        server_port=server_port,
        inline=False,
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        css=CSS,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR,
                        help="Directorio que contiene test/ de la release v1.0.")
    parser.add_argument("--share", action="store_true", help="Crear un enlace público temporal.")
    args = parser.parse_args()
    launch_demo(create_demo(args.test_dir), share=args.share)


if __name__ == "__main__":
    main()
