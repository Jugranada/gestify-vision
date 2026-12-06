"""Verifica que el entorno y el paquete compartido funcionan. Ejecutar desde la raíz del repo:

    python scripts/check_setup.py                       # sin pesos entrenados
    python scripts/check_setup.py --weights models/gestify_mobilenetv2.pth
    python scripts/check_setup.py --make-placeholder    # crea un modelo de prueba para desarrollar

El modelo de prueba tiene la misma arquitectura y el mismo formato que el real, pero su capa final es
aleatoria: sirve para construir la evaluación, la exportación y la interfaz antes de tener el .pth real.
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gestify import (  # noqa: E402
    CLASS_NAMES, GESTURE_MESSAGES, NUM_CLASSES, build_model, compute_metrics, load_model,
    preprocess_image,
)
from gestify.config import MODEL_DIR  # noqa: E402

PLACEHOLDER = MODEL_DIR / "modelo_de_prueba.pth"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None, help="Ruta a un .pth entrenado")
    parser.add_argument("--make-placeholder", action="store_true",
                        help=f"Guarda {PLACEHOLDER.name} (pesos ImageNet + capa final aleatoria)")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="No descargar pesos de ImageNet (sin internet)")
    args = parser.parse_args()

    print("torch", torch.__version__)
    assert NUM_CLASSES == 12 and set(GESTURE_MESSAGES) == set(CLASS_NAMES)

    if args.weights:
        model = load_model(args.weights)
    else:
        model = build_model(pretrained=not args.no_pretrained).eval()
        if args.make_placeholder:
            MODEL_DIR.mkdir(exist_ok=True)
            torch.save(model.state_dict(), PLACEHOLDER)
            print("Modelo de prueba guardado en", PLACEHOLDER)

    image = Image.new("RGB", (384, 512), (200, 160, 140))
    x = preprocess_image(image)
    with torch.no_grad():
        probs = model(x).softmax(dim=1)[0]
    pred = int(probs.argmax())
    print("Entrada:", tuple(x.shape), "| salida:", tuple(probs.shape))
    print(f"Predicción de prueba: {CLASS_NAMES[pred]} -> {GESTURE_MESSAGES[CLASS_NAMES[pred]]} ({probs[pred]:.2%})")

    m = compute_metrics([0, 1, 2, 2], [0, 1, 2, 1])
    print(f"compute_metrics OK (accuracy de ejemplo {m['accuracy']:.2f})")
    print("Todo en orden.")


if __name__ == "__main__":
    main()
