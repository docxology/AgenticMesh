import ast
import logging
import math
import operator
from typing import Dict, Any


from tool_component import ToolComponent
import models


logger = logging.getLogger(__name__)


# Bound parsing, traversal and numeric growth independently. The factorial of
# 512 fits within the integer budget, as do the corresponding permutations.
_MAX_EXPRESSION_LENGTH = 1024
_MAX_NODES = 128
_MAX_DEPTH = 32
_MAX_INTEGER_BITS = 4096
_MAX_EXPONENT = 4096
_MAX_COUNT = 512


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


def _check_tree(tree: ast.AST) -> None:
    """Check complexity before the recursive evaluator visits any operation."""
    pending = [(tree, 0)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("Arithmetic expression is too complex")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))


def _checked_number(value: object) -> int | float:
    """Only bounded real numbers may become operands of another operation."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a real number")
    if isinstance(value, int):
        if value.bit_length() > _MAX_INTEGER_BITS:
            raise ValueError("Integer exceeds the bit limit")
    elif not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def _check_power(base: int | float, exponent: int | float) -> None:
    """Reject large exponents and clearly oversized integer powers up front."""
    if abs(exponent) > _MAX_EXPONENT:
        raise ValueError("Exponent exceeds the limit")
    if isinstance(base, int) and isinstance(exponent, int) and exponent > 0:
        # A b-bit magnitude is at least 2**(b-1). The exact result is
        # checked again because this lower bound can underestimate its size.
        if (base.bit_length() - 1) * exponent >= _MAX_INTEGER_BITS:
            raise ValueError("Power exceeds the integer bit limit")


def _call_math(name: str, arguments: list[int | float]) -> int | float:
    """Apply function-specific budgets before invoking an allowed function."""
    if name in {"factorial", "comb", "perm"}:
        if any(not isinstance(arg, int) or not 0 <= arg <= _MAX_COUNT for arg in arguments):
            raise ValueError(f"math.{name} requires integer arguments from 0 to {_MAX_COUNT}")
    if name == "pow" and len(arguments) == 2:
        _check_power(arguments[0], arguments[1])
    if name == "lcm":
        # Bound every intermediate product of this variadic operation.
        result = 1
        for arg in arguments:
            if not isinstance(arg, int):
                raise ValueError("math.lcm requires integer arguments")
            result = math.lcm(result, arg)
            _checked_number(result)
        return result
    return _checked_number(_MATH_FUNCTIONS[name](*arguments))


def _evaluate_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        return _checked_number(node.value)

    if isinstance(node, ast.BinOp):
        operation = _BINARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        if isinstance(node.op, ast.Pow):
            _check_power(left, right)
        return _checked_number(operation(left, right))

    if isinstance(node, ast.UnaryOp):
        operation = _UNARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return _checked_number(operation(_evaluate_node(node.operand)))

    if isinstance(node, ast.Attribute):
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "math"
            and node.attr in _MATH_CONSTANTS
        ):
            return _checked_number(_MATH_CONSTANTS[node.attr])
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
        return _call_math(node.func.attr, arguments)

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def evaluate_arithmetic(expression: str) -> int | float:
    """Evaluate bounded arithmetic or raise ValueError for invalid input."""
    if not isinstance(expression, str) or len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expected an arithmetic string of at most {_MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression, mode="eval")
        _check_tree(tree)
        return _evaluate_node(tree.body)
    except (SyntaxError, ArithmeticError, TypeError, RecursionError, MemoryError) as exc:
        raise ValueError("Invalid arithmetic expression") from exc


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

        expression = parameters.get("expression")
        if not isinstance(expression, str) or not expression:
            raise ValueError("No expression provided for evaluation")

        try:
            result = evaluate_arithmetic(expression)
        except ValueError:
            logger.error("Math tool iid:%s rejected an expression", iid)
            raise
        logger.info("Math tool iid:%s completed", iid)
        return {"status": "COMPLETE", "value": result}
