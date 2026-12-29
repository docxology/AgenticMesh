# Tool contract

`tool_component.py` defines `ToolComponent`, the abstract base every tool implements:

| Method | Returns | Purpose |
|---|---|---|
| `info()` | `ToolInfoModel` | Name, purpose, description, module |
| `add_parameter(parameter)` | — | Register a `ToolParameterModel` |
| `parameters()` | `Dict[str, ToolParameterModel]` | The tool's declared parameters |
| `return_value()` | `ToolReturnValueModel` | The shape of what the tool returns |
| `async execute(iid, parameters)` | `Any` | Run the tool for interaction `iid` with `Dict[str, Any]` runtime values |

`models.py` holds the three dataclasses that describe a tool to its caller:

```python
@dataclass
class ToolParameterModel:
    name: str
    type: str
    description: str
    default: Optional[Any] = None
    required: bool = True

@dataclass
class ToolInfoModel:
    name: str
    purpose: str
    description: str
    module: str

@dataclass
class ToolReturnValueModel:
    type: str
    description: str
    properties: Optional[Dict[str, Any]] = None
```

Callers can inspect a tool’s declared parameters and return value before
execution. `parameters()` returns metadata objects that describe the inputs.
The abstract `execute` signature takes a `Dict[str, Any]` of runtime values
indexed by parameter name. The concrete `MathTool.execute` therefore expects
the actual expression string under `expression`, as shown below.

## Arithmetic example

`MathTool` accepts a required `expression` parameter and returns its evaluated
value with a `COMPLETE` status. Errors raise `ValueError`. Python determines
the result type, so integer inputs can produce an integer.

The implementation parses each expression with a restricted AST evaluator
rather than calling `eval`. It permits only numeric literals, unary and binary
arithmetic operators, and an explicit whitelist of `math` constants and
functions such as `math.sqrt`, `math.pi`, and `math.log`. Attribute access
outside that whitelist, imports, comprehensions, lambdas, and arbitrary calls
raise `ValueError`. Tool metadata does not provide an execution security
boundary; callers should still validate the inputs they forward.

The evaluator accepts up to 1,024 characters, 128 syntax tree nodes and
a depth of 32 from the expression root. Every operand and intermediate
result must be a finite real number. Integers are limited to 4,096 bits
and the absolute exponent of `**` or `math.pow` to 4,096. Arguments to
`math.factorial`, `math.perm` and `math.comb` must be integers from 0 to 512.
Exceeding a limit raises `ValueError`. These checks bound arithmetic work
in the local example. They do not provide process isolation or a timeout.

Run this example from the repository root. It uses the standard library.

```python
import asyncio
from tool import MathTool

tool = MathTool()
assert tool.parameters()["expression"].required
assert asyncio.run(tool.execute("example", {"expression": "3 * (2 + 4)"})) == {
    "status": "COMPLETE",
    "value": 18,
}
```
