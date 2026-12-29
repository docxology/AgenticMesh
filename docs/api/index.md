# AgenticMesh API index

This hand-maintained index maps local Python entry points to their source.
See the [interface guide](README.md) for state changes, errors and file
outputs, and the [tool contract](../tool-contract.md) for metadata fields.
Run examples from the repository root after installing the locked dependencies.

## Tool contract and arithmetic

| Module | Entry point | Input and result |
| --- | --- | --- |
| [models.py](../../models.py) | `ToolInfoModel`, `ToolParameterModel`, `ToolReturnValueModel` | Dataclasses describing a tool, an input and a return value. |
| [tool_component.py](../../tool_component.py) | `ToolComponent` | Implement `info()`, `add_parameter(parameter)`, `parameters()`, `return_value()` and `async execute(iid, parameters)`. The caller supplies an interaction ID and a dictionary of values. |
| [tool.py](../../tool.py) | `evaluate_arithmetic(expression)` | Evaluate a bounded arithmetic string and return a finite `int` or `float`. Invalid input raises `ValueError`. |
| [tool.py](../../tool.py) | `await MathTool().execute(iid, {"expression": text})` | Return `status` and the numeric `value`. The [arithmetic example](../tool-contract.md#arithmetic-example) documents the accepted input. |

```python
import asyncio

from tool import MathTool, evaluate_arithmetic

assert evaluate_arithmetic("math.sqrt(9)") == 3.0
result = asyncio.run(MathTool().execute("sum", {"expression": "4 + 5"}))
assert result == {"status": "COMPLETE", "value": 9}
```

## Synthetic Active Inference model

Add `active-inference/` to the import path for these modules. The
[controlled example](../verification.md) shows an observation flowing from
the environment into the agent.

| Module | Entry point | Input and result |
| --- | --- | --- |
| [tool_environment.py](../../active-inference/tool_environment.py) | `await EnvironmentTool().execute(iid, parameters)` | Supply an optional `action` name. Returns an observation index, its name and the valid actions. |
| [tool_active_inference.py](../../active-inference/tool_active_inference.py) | `ActiveInferenceTool(config_path=None)` and `await agent.execute(iid, {"observation": index})` | Load the bundled or supplied YAML model. An integer observation updates beliefs, policy and history and returns diagnostics plus a sampled action index and name. |
| [active_inference_utils.py](../../active-inference/active_inference_utils.py) | `ActiveInferenceUtils.load_configuration(config_path)` and `parameters_from_configuration(config)` | Validate a YAML mapping and convert it to model parameters with the [documented matrix axes](../active-inference.md#tool-calls-and-configuration). |
| [tool_simulation_active_inference.py](../../active-inference/tool_simulation_active_inference.py) | `main(log_dir="logs", n_steps=50)` | Run the simulation, write structured logs and return an exit status. |
| [tool_actinf_visualization.py](../../active-inference/tool_actinf_visualization.py) | `main(argv=None)` | Accept `--logs-dir` and `--vis-dir`, write diagnostic plots and return an exit status. |

Follow the [simulation and plotting instructions](../active-inference.md#setup-and-usage)
for working directories. The committed January 2025 diagnostics describe the
archived implementation.
