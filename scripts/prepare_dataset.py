"""Regenera la división train/valid/test exactamente como el cuaderno 01 (apartados 2.1 a 2.3)
y escribe el manifiesto `data/manifests/hagrid.json` (contrato `contracts/v1/dataset.schema.json`).

Uso (Colab o local, desde la raíz del repo):
    python scripts/prepare_dataset.py                 # 12.000 imágenes en gestify_dataset/ + manifiesto
    python scripts/prepare_dataset.py --splits test   # solo guarda las 1.200 de test (evaluación e interfaz)

Descarga el dataset completo de Hugging Face (~3,8 GB) porque la selección usa las etiquetas de todo el split.
Usa por defecto la revisión fijada en configs/config.json, la misma semilla (42), el mismo muestreo y el
mismo orden que el cuaderno: produce los mismos archivos <indice>.jpg.
Diferencia con el cuaderno: borra la carpeta destino antes de escribir, para no mezclar corridas.
El manifiesto siempre lista las 12.000 muestras, aunque solo se guarden las imágenes de algunos splits.
"""
import argparse
import hashlib
import json
import shutil
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gestify.config import (  # noqa: E402
    CLASS_NAMES, CLASS_TO_IDX, DATA_DIR, DATASET_NAME, DATASET_REVISION, IMAGES_PER_CLASS,
    MANIFEST_PATH, ROOT, SEED, TRAIN_RATIO, VALID_RATIO,
)


def select_indices(labels, original_classes, images_per_class=IMAGES_PER_CLASS, seed=SEED):
    """Apartado 2.2: 1.000 índices por clase, sin reemplazo, en el orden de CLASS_NAMES."""
    rng = np.random.default_rng(seed)
    selected = {}
    for class_name in CLASS_NAMES:
        indices = np.where(labels == original_classes.index(class_name))[0]
        if len(indices) < images_per_class:
            raise ValueError(f"No hay suficientes imágenes para {class_name}")
        selected[class_name] = rng.choice(indices, size=images_per_class, replace=False)
    return selected


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def save_splits(dataset_full, selected, out_dir=DATA_DIR, splits=("train", "valid", "test"),
                images_per_class=IMAGES_PER_CLASS):
    """Apartado 2.3: divide 70/20/10 por clase, descarta duplicados exactos y guarda JPG calidad 95.

    Devuelve (imágenes guardadas por split, filas del manifiesto).
    """
    out_dir = Path(out_dir)
    for split_name in splits:
        shutil.rmtree(out_dir / split_name, ignore_errors=True)
    n_train = int(images_per_class * TRAIN_RATIO)
    n_valid = int(images_per_class * VALID_RATIO)
    seen_hashes = set()
    counts = {}
    rows = []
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
                path = class_dir / f"{idx}.jpg"
                rows.append({
                    "sample_id": f"hagrid-{int(idx)}",
                    "source_index": int(idx),
                    "class_id": CLASS_TO_IDX[class_name],
                    "class_name": class_name,
                    "split": split_name,
                    "relative_path": _relative(path),
                    "rgb_sha256": image_hash,
                })
                if split_name in splits:
                    image.save(path, quality=95)
                    counts[split_name] = counts.get(split_name, 0) + 1
    return counts, rows


def write_manifest(rows, revision, path=MANIFEST_PATH):
    manifest = {
        "schema_version": 1,
        "dataset_repository": DATASET_NAME,
        "dataset_revision": revision,
        "source_split": "train",
        "samples": rows,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"],
                        choices=["train", "valid", "test"])
    parser.add_argument("--out", default=str(DATA_DIR))
    parser.add_argument("--revision", default=DATASET_REVISION,
                        help="Commit del dataset en Hugging Face (por defecto, el de configs/config.json)")
    parser.add_argument("--no-manifest", action="store_true", help="No escribir data/manifests/hagrid.json")
    args = parser.parse_args()

    from datasets import Image as HFImage
    from datasets import load_dataset

    dataset_full = load_dataset(DATASET_NAME, split="train", revision=args.revision)
    original_classes = dataset_full.features["label"].names
    dataset_full = dataset_full.cast_column("image", HFImage(decode=False))
    labels = np.array(dataset_full["label"])

    selected = select_indices(labels, original_classes)
    counts, rows = save_splits(dataset_full, selected, args.out, tuple(args.splits))
    print("Imágenes guardadas por split:", counts)
    print("Muestras en el manifiesto:", len(rows))
    if not args.no_manifest:
        print("Manifiesto:", write_manifest(rows, args.revision))


if __name__ == "__main__":
    main()
