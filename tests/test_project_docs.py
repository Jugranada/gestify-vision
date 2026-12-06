from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PlanningTests(unittest.TestCase):
    def test_traceability_covers_all_deliverables_and_live_demo(self):
        matrix = (ROOT / "docs/MATRIZ_TRAZABILIDAD.md").read_text(encoding="utf-8")
        tracked = set(re.findall(r"^\| (R-[A-GV]) \|", matrix, re.MULTILINE))
        self.assertEqual(tracked, {f"R-{letter}" for letter in "ABCDEFGV"})

    def test_task_ids_are_unique_and_dependencies_exist(self):
        tasks = (ROOT / "TASKS.md").read_text(encoding="utf-8")
        registered = re.findall(r"^\| (GV-\d+) \|", tasks, re.MULTILINE)
        self.assertGreater(len(registered), 12)
        self.assertEqual(len(registered), len(set(registered)))
        self.assertEqual(set(registered), set(re.findall(r"\bGV-\d+\b", tasks)))


if __name__ == "__main__":
    unittest.main()
