import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import unittest

from src.gestify.config import load_config


ROOT = Path(__file__).resolve().parents[1]


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT / "configs/config.json")
        cls.notebook_bytes = (ROOT / "notebooks/01_Gestify_Entrenamiento_Evaluacion.ipynb").read_bytes()
        cls.notebook = json.loads(cls.notebook_bytes)
        cls.baseline = json.loads((ROOT / "results/metrics/validation_baseline.json").read_text())
        cls.constants = {}
        for cell in cls.notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if source.lstrip().startswith(("!", "%")):
                continue
            for node in ast.parse(source).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    target = node.targets[0]
                    if isinstance(target, ast.Name):
                        try:
                            cls.constants[target.id] = ast.literal_eval(node.value)
                        except (ValueError, TypeError):
                            continue

    def test_original_notebook_digest(self):
        digest = hashlib.sha256(self.notebook_bytes).hexdigest()
        self.assertEqual(digest, self.baseline["notebook_sha256"])

    def test_class_order_and_messages_match_executed_notebook(self):
        classes = self.config["classes"]
        self.assertEqual([c["id"] for c in classes], list(range(12)))
        self.assertEqual([c["class_name"] for c in classes], self.constants["CLASS_NAMES"])
        self.assertEqual(
            {c["class_name"]: c["message"] for c in classes},
            self.constants["GESTURE_MESSAGES"],
        )

    def test_training_configuration_matches_notebook(self):
        config = self.config
        expected = {
            "SEED": config["training"]["seed"],
            "BATCH_SIZE": config["training"]["batch_size"],
            "EPOCHS": config["training"]["epochs"],
            "LEARNING_RATE": config["training"]["learning_rate"],
            "IMAGE_SIZE": config["input"]["height"],
            "IMAGENET_MEAN": config["input"]["mean"],
            "IMAGENET_STD": config["input"]["std"],
            "IMAGES_PER_CLASS": config["dataset"]["samples_per_class"],
            "DATASET_NAME": config["dataset"]["repository"],
        }
        for key, expected_value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(self.constants[key], expected_value)

    def test_split_counts_match_archived_execution(self):
        dataset = self.config["dataset"]
        ratios = dataset["ratios"]
        self.assertAlmostEqual(sum(ratios.values()), 1.0)
        self.assertEqual(
            dataset["counts"],
            {
                split: round(fraction * dataset["samples_per_class"] * len(self.config["classes"]))
                for split, fraction in ratios.items()
            },
        )
        outputs = "".join(
            "".join(output.get("text", ""))
            for cell in self.notebook["cells"]
            for output in cell.get("outputs", [])
        )
        count_output = re.search(r"Train: (\d+)\s+Valid: (\d+)\s+Test: (\d+)", outputs)
        self.assertIsNotNone(count_output)
        self.assertEqual(
            list(map(int, count_output.groups())),
            [dataset["counts"][split] for split in ("train", "valid", "test")],
        )

    def test_selected_epoch_is_validation_only(self):
        self.assertEqual(self.baseline["selection_split"], "valid")
        self.assertEqual(self.baseline["selection_metric"], "macro_f1")
        self.assertEqual(self.baseline["selected_epoch"], self.config["model"]["selected_epoch"])
        self.assertNotIn("test", self.baseline["metrics"])
        self.assertEqual(self.config["model"]["selection_split"], "valid")

    def test_curves_are_original_notebook_outputs(self):
        for item in self.baseline["figures"]:
            with self.subTest(path=item["path"]):
                cell = self.notebook["cells"][item["notebook_cell"] - 1]
                png = next(o["data"]["image/png"] for o in cell["outputs"] if "image/png" in o.get("data", {}))
                self.assertEqual((ROOT / item["path"]).read_bytes(), base64.b64decode("".join(png)))


if __name__ == "__main__":
    unittest.main()
