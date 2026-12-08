"""Comprueba que los artefactos de la ejecución definitiva estén completos y sean coherentes entre sí.

No necesita PyTorch: verifica hashes, conteos y que los reportes originales coincidan con los
transcritos. La verificación con inferencia real está documentada en models/README.md.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
ORIGINALES = ROOT / "results" / "metrics" / "originales"
MANIFEST = ROOT / "data" / "manifests" / "dataset_manifest.csv"
RUN_ID = "20261206T172210_329513Z"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "configs/config.json").read_text(encoding="utf-8"))
        cls.labels = [c["class_name"] for c in cls.config["classes"]]
        cls.sums = {}
        for line in (MODELS / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            cls.sums[name.strip()] = digest

    def test_model_files_match_sha256sums(self):
        self.assertEqual(set(self.sums), {"gestify_mobilenetv2.pth", "gestify_mobilenetv2.pte"})
        for name, digest in self.sums.items():
            with self.subTest(name=name):
                self.assertEqual(sha256(MODELS / name), digest)

    def test_config_points_to_the_versioned_checkpoint(self):
        model = self.config["model"]
        self.assertEqual(model["checkpoint_sha256"], self.sums["gestify_mobilenetv2.pth"])
        self.assertTrue((ROOT / model["checkpoint_path"]).is_file())
        self.assertTrue((ROOT / self.config["export"]["path"]).is_file())

    def test_pte_matches_parity_record(self):
        parity = json.loads((ROOT / "results/metrics/executorch_parity.json").read_text())
        export = json.loads((MODELS / "export_metadata.json").read_text())
        self.assertEqual((MODELS / "gestify_mobilenetv2.pte").stat().st_size, parity["pte_size_bytes"])
        self.assertEqual(export["run_id"], RUN_ID)
        self.assertEqual(export["top1_agreement"], 1.0)
        self.assertEqual((export["precision"], export["backend"]), ("FP32", "XNNPACK"))

    def test_training_config_matches_canonical_config(self):
        training = json.loads((MODELS / "training_config.json").read_text(encoding="utf-8"))
        self.assertEqual(training["class_names"], self.labels)
        self.assertEqual(training["gesture_messages"], {c["class_name"]: c["message"] for c in self.config["classes"]})
        self.assertEqual(training["best_epoch"], self.config["model"]["selected_epoch"])
        history = read_csv(MODELS / "training_history.csv")
        self.assertEqual(len(history), self.config["training"]["epochs"])
        best = max(range(len(history)), key=lambda i: float(history[i]["valid_macro_f1"]))
        self.assertEqual(best + 1, training["best_epoch"])

    def test_manifest_counts_and_uniqueness(self):
        rows = read_csv(MANIFEST)
        self.assertEqual(len(rows), 12000)
        self.assertEqual(Counter(r["split"] for r in rows), self.config["dataset"]["counts"])
        per_class = Counter((r["split"], r["class_name"]) for r in rows)
        for label in self.labels:
            for split, n in (("train", 700), ("valid", 200), ("test", 100)):
                self.assertEqual(per_class[(split, label)], n, (split, label))
        self.assertEqual(len({r["sha256"] for r in rows}), 12000)
        self.assertEqual(len({r["original_index"] for r in rows}), 12000)
        for r in rows:
            self.assertEqual(self.labels[int(r["label"])], r["class_name"])

    def test_original_reports_match_transcribed_results(self):
        original = json.loads((ORIGINALES / "test_summary.json").read_text())
        transcribed = json.loads((ROOT / "results/metrics/test_summary.json").read_text())
        for key in ("accuracy", "macro_f1", "correct", "best_epoch", "best_valid_macro_f1"):
            self.assertEqual(original[key], transcribed[key], key)

        predictions = read_csv(ORIGINALES / "test_predictions.csv")
        test_paths = {r["relative_path"] for r in read_csv(MANIFEST) if r["split"] == "test"}
        self.assertEqual({p["relative_path"] for p in predictions}, test_paths)
        self.assertEqual(sum(p["true_label"] == p["pred_label"] for p in predictions), original["correct"])

        comparison = read_csv(ORIGINALES / "prediction_comparison.csv")
        self.assertEqual(len(comparison), 1200)
        self.assertTrue(all(c["pytorch"] == c["executorch"] for c in comparison))


if __name__ == "__main__":
    unittest.main()
