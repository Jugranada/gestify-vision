"""Comprueba las predicciones que devuelve la API Gradio frente al test archivado."""

import argparse
import csv
import json
import sys
from pathlib import Path
from random import Random

from gradio_client import Client, handle_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gestify.catalog import load_test_catalog  # noqa: E402
from src.gestify.config import CLASS_NAMES, ROOT  # noqa: E402
from src.gestify.inference import make_prediction  # noqa: E402

REFERENCE = ROOT / "results" / "metrics" / "originales" / "test_predictions.csv"


def verify_interface(url, test_dir, *, sample_count=20, seed=42):
    """Usa la misma API de Gradio que la interfaz e incluye el selector de test."""
    catalog = load_test_catalog(test_dir)
    if not 1 <= sample_count <= len(catalog):
        raise ValueError("La cantidad de muestras debe estar entre 1 y el tamaño del test.")
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        expected = {row["relative_path"]: int(row["pred_label"]) for row in csv.DictReader(stream)}

    client = Client(url, verbose=False)
    selected = Random(seed).sample(sorted(catalog), sample_count)
    checks = []
    for key in selected:
        sample = catalog[key]
        result = client.predict(handle_file(str(sample.path)), api_name="/predict")[-1]
        if result != make_prediction(result["probabilities"], result["inference_time_ms"]):
            raise ValueError(f"Respuesta v1 inconsistente para {key}.")
        checks.append({
            "relative_path": key,
            "true_class": sample.class_name,
            "expected_class": CLASS_NAMES[expected[key]],
            "predicted_class": result["class_name"],
            "message": result["message"],
            "matches_reference": result["class_id"] == expected[key],
        })

    picker_key = selected[0]
    picker = client.predict(picker_key, api_name="/predict_test")[-1]
    matches_picker = picker["class_id"] == expected[picker_key]
    matches = sum(row["matches_reference"] for row in checks)
    return {
        "run_id": json.loads((ROOT / "models/export_metadata.json").read_text())["run_id"],
        "seed": seed,
        "sample_count": sample_count,
        "matches_reference": matches,
        "test_selector": {"relative_path": picker_key, "matches_reference": matches_picker},
        "passed": matches == sample_count and matches_picker,
        "predictions": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="URL HTTP de la interfaz, local o de Gradio.")
    parser.add_argument("--test-dir", type=Path, default=ROOT / "gestify_test")
    parser.add_argument("--output", type=Path, help="Ruta opcional para guardar el reporte en JSON.")
    args = parser.parse_args()

    report = verify_interface(args.url, args.test_dir)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f'{report["matches_reference"]}/{report["sample_count"]} predicciones coinciden con la referencia.')
    print(f'Selector de test: {"OK" if report["test_selector"]["matches_reference"] else "diferencia detectada"}')
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
