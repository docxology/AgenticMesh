import asyncio
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tool import MathTool, evaluate_arithmetic


class MathToolTests(unittest.TestCase):
    def run_expression(self, expression):
        return asyncio.run(MathTool().execute("test", {"expression": expression}))

    def test_allowed_arithmetic(self):
        self.assertEqual(self.run_expression("3 * (2 + 4)")["value"], 18)
        self.assertAlmostEqual(self.run_expression("math.sqrt(9) + 1")["value"], 4.0)
        self.assertAlmostEqual(self.run_expression("math.pi * 2")["value"], 6.283185307179586)
        self.assertEqual(self.run_expression("2 ** 3 + 7 // 2")["value"], 11)
        self.assertEqual(self.run_expression("-(4 - 1)")["value"], -3)

    def test_bounded_arithmetic_and_integer_functions(self):
        self.assertEqual(evaluate_arithmetic("math.factorial(5)"), 120)
        self.assertEqual(evaluate_arithmetic("math.comb(8, 2)"), 28)
        self.assertEqual(evaluate_arithmetic("math.comb(512, 1)"), 512)
        self.assertEqual(evaluate_arithmetic("math.perm(6, 2)"), 30)
        self.assertEqual(evaluate_arithmetic("math.lcm(6, 10, 15)"), 30)
        self.assertEqual(evaluate_arithmetic("math.lcm()"), 1)
        self.assertEqual(evaluate_arithmetic("math.pow(2, -3)"), 0.125)
        self.assertEqual(evaluate_arithmetic("2 ** 4095").bit_length(), 4096)

    def test_numeric_limits_apply_to_intermediate_values(self):
        for expression in (
            "1 ** (4096 + 1)",
            "math.pow(1, -4097)",
            "2 ** 4096",
            "3 ** 3000",
            "(2 ** 2048 * 2 ** 2048) % 2",
            "math.lcm(2 ** 2048, 2 ** 2048 + 1)",
            "math.factorial(513)",
            "math.comb(513, 1)",
            "math.perm(513, 1)",
            "math.perm(2, 513)",
            "math.inf",
            "math.nan",
            "1e309",
            "1e308 * 2",
            "(1e308 * 2) ** 0",
            "(-1) ** 0.5",
            "math.exp(1000)",
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                evaluate_arithmetic(expression)

    def test_expression_budgets(self):
        self.assertEqual(evaluate_arithmetic("1".ljust(1024)), 1)
        for expression in (
            "1".ljust(1025),
            "-" * 33 + "1",
            "math.gcd(" + ",".join(["1"] * 128) + ")",
        ):
            with self.subTest(size=len(expression)), self.assertRaises(ValueError):
                evaluate_arithmetic(expression)

    def test_invalid_tool_input_raises_value_error(self):
        for expression in (False, 3, None, "math.comb(1)", "1 / 0", "1 ** 4097"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                self.run_expression(expression)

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
