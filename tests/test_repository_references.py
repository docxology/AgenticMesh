"""Local checks for the public entry-point index and manuscript workflow."""

import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


class RepositoryReferenceTests(unittest.TestCase):
    def test_manuscript_actions_have_full_revisions_and_version_comments(self):
        text = (ROOT / ".github/workflows/manuscript-validation.yml").read_text(encoding="utf-8")
        steps = yaml.safe_load(text)["jobs"]["manuscript"]["steps"]
        references = [step["uses"] for step in steps if "uses" in step]
        self.assertTrue(references)
        for reference in references:
            with self.subTest(reference=reference):
                self.assertRegex(reference, r"^[^@]+@[a-f0-9]{40}$")
                self.assertRegex(text, rf"{re.escape(reference)}\s+# v\d+\.\d+\.\d+\b")

    def test_api_index_points_to_concrete_interfaces(self):
        index = ROOT / "docs/api/index.md"
        text = index.read_text(encoding="utf-8")
        targets = re.findall(r"\]\(([^)]+)\)", text)
        for module in (
            "models.py",
            "tool.py",
            "tool_component.py",
            "active-inference/tool_active_inference.py",
            "active-inference/tool_environment.py",
        ):
            with self.subTest(module=module):
                self.assertIn(f"../../{module}", targets)
        for target in targets:
            with self.subTest(target=target):
                self.assertTrue((index.parent / target.split("#", 1)[0]).is_file())


if __name__ == "__main__":
    unittest.main()
