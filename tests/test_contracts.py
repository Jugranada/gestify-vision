import json
from collections import Counter
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator

from src.gestify.config import load_config


ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "contracts" / "v1"
MANIFEST = ROOT / "data" / "manifests" / "hagrid.json"
LABELS = ["like", "dislike", "stop", "ok", "call", "fist", "rock", "peace", "mute", "three", "four", "no_gesture"]


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT / "configs/config.json")

    def validator(self, name):
        return Draft202012Validator(json.loads((SCHEMAS / f"{name}.schema.json").read_text()))

    def test_all_schemas_are_valid(self):
        for path in SCHEMAS.glob("*.schema.json"):
            with self.subTest(path=path.name):
                Draft202012Validator.check_schema(json.loads(path.read_text()))

    def test_canonical_configuration(self):
        self.validator("config").validate(self.config)
        self.assertEqual([record["class_name"] for record in self.config["classes"]], LABELS)
        self.assertEqual(len({record["hagrid_label_id"] for record in self.config["classes"]}), len(LABELS))
        self.assertEqual(self.config["export"]["input_shape"], [1, 3, 224, 224])
        self.assertEqual(self.config["export"]["output_shape"], [1, 12])

    def test_prediction_contract_accepts_neutral_rejection(self):
        case = self.neutral_case()
        self.validator("prediction").validate(case)
        self.assertEqual(case["confidence"], case["probabilities"][case["class_id"]])

    def test_prediction_contract_rejects_neutral_as_recognized(self):
        case = self.neutral_case()
        case["recognized"] = True
        self.assertFalse(self.validator("prediction").is_valid(case))

    def test_prediction_contract_accepts_low_confidence_rejection(self):
        case = self.neutral_case()
        case.update(
            class_id=0, class_name="like", gesture_name="Pulgar arriba",
            confidence=0.15, probabilities=[0.15] + [0.85 / 11] * 11,
            rejection_reason="low_confidence",
        )
        self.validator("prediction").validate(case)

    def test_evaluation_contract_requires_test(self):
        self.assertEqual(
            self.validator("evaluation").schema["properties"]["split"]["const"],
            "test",
        )

    def test_benchmark_accepts_negative_reduction(self):
        reduction_schema = self.validator("benchmark").schema["properties"]["reduction_percent"]
        Draft202012Validator(reduction_schema).validate({"file_size": -3, "ram": -10, "latency": 5})

    @unittest.skipUnless(MANIFEST.is_file(), "hagrid.json es opcional (scripts/prepare_dataset.py); el manifiesto oficial lo prueba test_artifacts")
    def test_real_manifest_counts_ids_and_hashes(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.validator("dataset").validate(manifest)
        self.assertEqual(manifest["dataset_revision"], self.config["dataset"]["revision"])
        self.assertEqual(manifest["dataset_repository"], self.config["dataset"]["repository"])
        rows = manifest["samples"]
        self.assertEqual(Counter(row["split"] for row in rows), self.config["dataset"]["counts"])
        for key in ("sample_id", "source_index", "rgb_sha256", "relative_path"):
            self.assertEqual(len({row[key] for row in rows}), len(rows), key)
        counts = Counter((r["split"], r["class_name"]) for r in rows)
        for row in rows:
            self.assertEqual(row["class_name"], LABELS[row["class_id"]])
        for split, size in self.config["dataset"]["counts"].items():
            for name in LABELS:
                self.assertEqual(counts[split, name], size // len(LABELS))

    @staticmethod
    def neutral_case():
        return {
            "class_id": 11,
            "class_name": "no_gesture",
            "gesture_name": "Sin gesto válido",
            "message": "Gesto no reconocido",
            "confidence": 1,
            "probabilities": [0] * 11 + [1],
            "recognized": False,
            "inference_time_ms": 0,
            "rejection_reason": "no_gesture",
        }


if __name__ == "__main__":
    unittest.main()
