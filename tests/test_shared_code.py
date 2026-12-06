import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

from src.gestify import config as shared


ROOT = Path(__file__).resolve().parents[1]


class SharedCodeTests(unittest.TestCase):
    """El paquete src/gestify debe seguir a configs/config.json, sin copias a mano."""

    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "configs/config.json").read_text(encoding="utf-8"))

    def test_classes_and_messages_follow_config(self):
        classes = sorted(self.config["classes"], key=lambda c: c["id"])
        self.assertEqual(shared.CLASS_NAMES, [c["class_name"] for c in classes])
        self.assertEqual(shared.GESTURE_MESSAGES, {c["class_name"]: c["message"] for c in classes})
        self.assertEqual(shared.NUM_CLASSES, self.config["model"]["num_classes"])

    def test_preprocessing_follows_config(self):
        self.assertEqual(shared.IMAGE_SIZE, self.config["input"]["height"])
        self.assertEqual(shared.IMAGENET_MEAN, self.config["input"]["mean"])
        self.assertEqual(shared.IMAGENET_STD, self.config["input"]["std"])

    def test_dataset_revision_is_pinned_and_used_by_script(self):
        self.assertRegex(shared.DATASET_REVISION, r"^[0-9a-f]{40}$")
        script = (ROOT / "scripts/prepare_dataset.py").read_text(encoding="utf-8")
        self.assertIn("default=DATASET_REVISION", script)

    def test_artifact_paths_follow_config(self):
        self.assertEqual(shared.MODEL_PATH, ROOT / self.config["model"]["checkpoint_path"])
        self.assertEqual(shared.PTE_PATH, ROOT / self.config["export"]["path"])

    def test_package_import_does_not_require_torch(self):
        code = "import sys; sys.path.insert(0, 'src'); import gestify; print('torch' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "False")

    def test_no_hugging_face_space_left(self):
        self.assertFalse((ROOT / "space").exists())
        for path in [ROOT / "README.md", *ROOT.glob("docs/*.md"), ROOT / "SPEC.md", ROOT / "PLAN.md"]:
            with self.subTest(path=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertIsNone(re.search(r"\bgradio\.app\b|space/app\.py|huggingface\.co/spaces", text))


if __name__ == "__main__":
    unittest.main()
