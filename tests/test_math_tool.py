import asyncio
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tool import MathTool


class MathToolTests(unittest.TestCase):
    def run_expression(self, expression):
        return asyncio.run(MathTool().execute("test", {"expression": expression}))

    def test_allowed_arithmetic(self):
        self.assertEqual(self.run_expression("3 * (2 + 4)")["value"], 18)
        self.assertAlmostEqual(self.run_expression("math.sqrt(9) + 1")["value"], 4.0)
        self.assertAlmostEqual(self.run_expression("math.pi * 2")["value"], 6.283185307179586)
        self.assertEqual(self.run_expression("2 ** 3 + 7 // 2")["value"], 11)
        self.assertEqual(self.run_expression("-(4 - 1)")["value"], -3)

    def test_unsafe_expressions_are_rejected(self):
        unsafe = [
            "math.__dict__",
            "().__class__",
            "__import__('os')",
            "'a'.__class__",
            "__builtins__",
            "[x for x in range(3)]",
            "(lambda: 1)()",
            "open('file')",
            "math.sqrt.__call__(4)",
            "eval('1 + 1')",
        ]
        for expression in unsafe:
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    self.run_expression(expression)

    def test_invalid_syntax_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.run_expression("2 +")

    def test_no_eval_or_exec_in_source(self):
        source = (ROOT / "tool.py").read_text()
        self.assertNotRegex(source, r"\b(?:eval|exec)\s*\(")


if __name__ == "__main__":
    unittest.main()
