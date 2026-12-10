import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator

from src.gestify.catalog import load_test_catalog
from src.gestify.config import CLASS_NAMES, CONFIG, ROOT
from src.gestify.inference import make_prediction


class InterfaceTests(unittest.TestCase):
    def test_class_index_and_spanish_message_follow_the_prediction_contract(self):
        scores = [0.0] * 12
        scores[4] = 1.0
        result = make_prediction(scores, 7.8)
        schema = json.loads((ROOT / "contracts/v1/prediction.schema.json").read_text())
        Draft202012Validator(schema).validate(result)
        self.assertEqual((result["class_name"], result["message"]), ("call", "Necesito asistencia"))
        self.assertTrue(result["recognized"])

    def test_neutral_class_is_rejected(self):
        result = make_prediction([0.0] * 11 + [1.0], 1.0)
        self.assertEqual(result["message"], "Gesto no reconocido")
        self.assertEqual(result["rejection_reason"], "no_gesture")
        self.assertFalse(result["recognized"])

    def test_unvalidated_threshold_keeps_the_model_prediction(self):
        scores = [0.6, 0.4] + [0.0] * 10
        with patch.dict(CONFIG["inference"], {"threshold_validated": False}):
            result = make_prediction(scores, 1.0)
        self.assertTrue(result["recognized"])
        self.assertEqual(result["message"], "Estoy bien")
        with patch.dict(CONFIG["inference"], {"threshold_validated": True}):
            result = make_prediction(scores, 1.0)
        self.assertEqual(result["rejection_reason"], "low_confidence")

    def test_catalog_uses_real_labels_and_detects_modified_images(self):
        data = b"imagen de prueba de integridad"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                rows = csv.writer(stream)
                rows.writerow(["split", "class_name", "label", "original_index", "relative_path", "sha256"])
                for index, name in enumerate(CLASS_NAMES):
                    relative = f"test/{name}/{index}.jpg"
                    image = root / relative
                    image.parent.mkdir(parents=True)
                    image.write_bytes(data)
                    rows.writerow(["test", name, index, index, relative, sha256(data).hexdigest()])

            with patch.dict(CONFIG["dataset"]["counts"], {"test": len(CLASS_NAMES)}):
                catalog = load_test_catalog(root, manifest)
                self.assertEqual(catalog["test/like/0.jpg"].class_name, "like")
                catalog["test/like/0.jpg"].path.write_bytes(b"archivo modificado")
                with self.assertRaisesRegex(ValueError, "SHA-256 incorrecto"):
                    load_test_catalog(root, manifest)
