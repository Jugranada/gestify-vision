"""Catálogo de muestras de la release v1.0, indexadas por ruta."""

import csv
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path, PurePosixPath

from .config import CLASS_NAMES, CONFIG, NUM_CLASSES, ROOT

TEST_MANIFEST = ROOT / "data" / "manifests" / "dataset_manifest.csv"


@dataclass(frozen=True)
class TestSample:
    path: Path
    class_name: str


def load_test_catalog(root, manifest_path=TEST_MANIFEST):
    """Verifica la integridad del split y devuelve el catálogo completo de test."""
    root = Path(root).resolve()
    catalog = {}
    support = Counter()
    with Path(manifest_path).open(encoding="utf-8", newline="") as manifest:
        for row in csv.DictReader(manifest):
            if row["split"] != "test":
                continue
            class_name = row["class_name"]
            index = row["original_index"]
            label = int(row["label"])
            relative = PurePosixPath(row["relative_path"])
            if (
                not 0 <= label < NUM_CLASSES
                or CLASS_NAMES[label] != class_name
                or not index.isdecimal()
                or relative.parts != ("test", class_name, f"{index}.jpg")
                or relative.as_posix() in catalog
            ):
                raise ValueError(f"Entrada de test inconsistente: {relative}")

            path = root.joinpath(*relative.parts).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"La muestra está fuera de la carpeta de test: {relative}")
            if not path.is_file():
                raise FileNotFoundError(f"Falta {relative}. Extrae el test.zip de v1.0 en {root}.")
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"SHA-256 incorrecto para {relative}. Usa el test.zip de v1.0.")
            catalog[relative.as_posix()] = TestSample(path, class_name)
            support[class_name] += 1

    total = CONFIG["dataset"]["counts"]["test"]
    expected_support = dict.fromkeys(CLASS_NAMES, total // NUM_CLASSES)
    if len(catalog) != total or support != expected_support:
        raise ValueError(f"El catálogo debe tener {total} muestras repartidas por igual entre las clases.")
    return catalog
