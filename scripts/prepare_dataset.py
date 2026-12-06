"""Regenera la división train/valid/test exactamente como el cuaderno 01 (celdas 10, 12 y 14).

Uso (Colab o local, desde la raíz del repo):
    python scripts/prepare_dataset.py                 # 12.000 imágenes en gestify_dataset/
    python scripts/prepare_dataset.py --splits test   # solo las 1.200 de test (para evaluar o para la interfaz)

Descarga el dataset completo de Hugging Face (~3,8 GB) porque la selección usa las etiquetas de todo el split.
Misma semilla (42), mismo muestreo y mismo orden que el cuaderno: produce los mismos archivos <indice>.jpg.
Diferencia con el cuaderno: borra la carpeta destino antes de escribir, para no mezclar corridas.
"""
import argparse
import hashlib
import shutil
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gestify.config import (  # noqa: E402
    CLASS_NAMES, DATA_DIR, DATASET_NAME, IMAGES_PER_CLASS, SEED, TRAIN_RATIO, VALID_RATIO,
)


def select_indices(labels, original_classes, images_per_class=IMAGES_PER_CLASS, seed=SEED):
    """Celda 12: 1.000 índices por clase, sin reemplazo, en el orden de CLASS_NAMES."""
    rng = np.random.default_rng(seed)
    selected = {}
    for class_name in CLASS_NAMES:
        indices = np.where(labels == original_classes.index(class_name))[0]
        if len(indices) < images_per_class:
            raise ValueError(f"No hay suficientes imágenes para {class_name}")
        selected[class_name] = rng.choice(indices, size=images_per_class, replace=False)
    return selected


def save_splits(dataset_full, selected, out_dir=DATA_DIR, splits=("train", "valid", "test"),
                images_per_class=IMAGES_PER_CLASS):
    """Celda 14: divide 70/20/10 por clase, descarta duplicados exactos y guarda JPG calidad 95."""
    out_dir = Path(out_dir)
    for split_name in splits:
        shutil.rmtree(out_dir / split_name, ignore_errors=True)
    n_train = int(images_per_class * TRAIN_RATIO)
    n_valid = int(images_per_class * VALID_RATIO)
    seen_hashes = set()
    counts = {}
    for class_name, indices in selected.items():
        parts = {
            "train": indices[:n_train],
            "valid": indices[n_train:n_train + n_valid],
            "test": indices[n_train + n_valid:],
        }
        for split_name, split_indices in parts.items():
            class_dir = out_dir / split_name / class_name
            if split_name in splits:
                class_dir.mkdir(parents=True, exist_ok=True)
            for idx in split_indices:
                image_data = dataset_full[int(idx)]["image"]
                if image_data["bytes"] is not None:
                    image = Image.open(BytesIO(image_data["bytes"]))
                else:
                    image = Image.open(image_data["path"])
                image = image.convert("RGB")
                # El hash se calcula para todos los splits, como en el cuaderno, para que el
                # descarte de duplicados sea el mismo aunque solo se guarde el test.
                image_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                if image_hash in seen_hashes:
                    continue
                seen_hashes.add(image_hash)
                if split_name in splits:
                    image.save(class_dir / f"{idx}.jpg", quality=95)
                    counts[split_name] = counts.get(split_name, 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"],
                        choices=["train", "valid", "test"])
    parser.add_argument("--out", default=str(DATA_DIR))
    parser.add_argument("--revision", default=None,
                        help="Commit del dataset en Hugging Face, para fijar la versión exacta")
    args = parser.parse_args()

    from datasets import Image as HFImage
    from datasets import load_dataset

    dataset_full = load_dataset(DATASET_NAME, split="train", revision=args.revision)
    original_classes = dataset_full.features["label"].names
    dataset_full = dataset_full.cast_column("image", HFImage(decode=False))
    labels = np.array(dataset_full["label"])

    selected = select_indices(labels, original_classes)
    counts = save_splits(dataset_full, selected, args.out, tuple(args.splits))
    print("Imágenes guardadas por split:", counts)


if __name__ == "__main__":
    main()
