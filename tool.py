import ast
import logging
import math
import operator
from typing import Dict, Any


from tool_component import ToolComponent
import models


logger = logging.getLogger(__name__)


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_CONSTANTS = {
    "e": math.e,
    "inf": math.inf,
    "nan": math.nan,
    "pi": math.pi,
    "tau": math.tau,
}

_MATH_FUNCTIONS = {
    name: getattr(math, name)
    for name in (
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "ceil",
        "comb",
        "copysign",
        "cos",
        "cosh",
        "degrees",
        "dist",
        "exp",
        "fabs",
        "factorial",
        "floor",
        "fmod",
        "gcd",
        "hypot",
        "isclose",
        "isfinite",
        "isinf",
        "isnan",
        "lcm",
        "log",
        "log10",
        "log2",
        "perm",
        "pow",
        "radians",
        "remainder",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "trunc",
    )
}


def _evaluate_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal: {node.value!r}")
        return node.value

    if isinstance(node, ast.BinOp):
        operation = _BINARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        try:
            return operation(_evaluate_node(node.left), _evaluate_node(node.right))
        except (ArithmeticError, ValueError) as exc:
            raise ValueError(f"Invalid arithmetic operation: {exc}") from exc

    if isinstance(node, ast.UnaryOp):
        operation = _UNARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return operation(_evaluate_node(node.operand))

    if isinstance(node, ast.Attribute):
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "math"
            and node.attr in _MATH_CONSTANTS
        ):
            return _MATH_CONSTANTS[node.attr]
        raise ValueError(f"Unsupported attribute access: {ast.unparse(node)}")

    if isinstance(node, ast.Call):
        if (
            not isinstance(node.func, ast.Attribute)
            or not isinstance(node.func.value, ast.Name)
            or node.func.value.id != "math"
            or node.func.attr not in _MATH_FUNCTIONS
        ):
            raise ValueError(f"Unsupported function call: {ast.unparse(node.func)}")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported")
        arguments = [_evaluate_node(argument) for argument in node.args]
        try:
            return _MATH_FUNCTIONS[node.func.attr](*arguments)
        except (ArithmeticError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid math call: {exc}") from exc

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def evaluate_arithmetic(expression: str) -> int | float:
    """Evaluate an arithmetic-only expression without executing Python code."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid arithmetic expression: {exc}") from exc
    result = _evaluate_node(tree)
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise ValueError("Expression did not evaluate to a real number")
    return result


class MathTool(ToolComponent):
    """Tool to evaluate arithmetic expressions with a restricted AST evaluator."""


    def __init__(self):
        self.tool_parameters: Dict[str, models.ToolParameterModel] = {}
        self._load_parameters()

        self.tool_info = models.ToolInfoModel(
            name="tool.math",
            purpose="Calculates results of a mathematical expression.",
            description="Calculates results of an arithmetic expression using numeric literals, arithmetic operators, and whitelisted math constants and functions.",
            module="tools.brodagroupsoftware.math.tool"
        )


    def info(self) -> models.ToolInfoModel:
        return self.tool_info


    def add_parameter(self, parameter: models.ToolParameterModel):
        logger.debug(f"Adding parameter:{parameter}")
        self.tool_parameters[parameter.name] = parameter


    def parameters(self) -> Dict[str, models.ToolParameterModel]:
        return self.tool_parameters


    def _load_parameters(self):
        logger.debug("Loading parameters")
        expression = models.ToolParameterModel(
            name="expression",
            type="string",
            description="The mathematical expression to evaluate, e.g., '3 * (2 + 4) / 5'."
        )
        self.tool_parameters[expression.name] = expression


    def return_value(self) -> models.ToolReturnValueModel:
        tool_return_value = models.ToolReturnValueModel(
            type="float",
            description="The result of evaluating the mathematical expression."
        )
        return tool_return_value


    async def execute(self, iid: str, parameters: Dict[str, Any]) -> Any:

        logger.info(f"Math tool iid:{iid} math tool with parameters: {parameters}")

        # Extract the expression from parameters
        expression = parameters.get("expression")
        if not expression:
            raise ValueError("No expression provided for evaluation")

        # Evaluate the arithmetic expression with the restricted AST evaluator
        try:
            result = evaluate_arithmetic(expression)
        except ValueError:
            logger.error(f"Failed to evaluate expression '{expression}'", exc_info=True)
            raise
        logger.debug(f"Result of the expression '{expression}': {result}")

        output = {
            "status": "COMPLETE",
            "value": result
        }
        msg = (
            "\n *********"
            "\n *"
            "\n * " + f"Tool: {self.tool_info.name}"
            "\n * " + f"Math tool iid:{iid} math tool with parameters: {parameters}"
            "\n * " + f"Output: {str(output)[:100] + '...' + f' (total length: {len(str(output))})' if len(str(output)) > 100 else str(output)}"
            "\n *"
            "\n *********"
        )
        logger.info(msg)
        return output

