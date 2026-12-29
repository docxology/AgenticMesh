# AgenticMesh interfaces

AgenticMesh provides local Python modules with an asynchronous tool contract.
The [entry-point index](index.md) is maintained alongside these source modules.
The [tool contract](../tool-contract.md) describes the metadata and call
convention. The [simulation guide](../active-inference.md) explains how to
prepare dependencies and run the demonstration from a checkout.

| Interface | Inputs, results, and effects |
| --- | --- |
| [`models`](../../models.py) | `ToolInfoModel`, `ToolParameterModel`, and `ToolReturnValueModel` describe the tool, its input fields, and its result. |
| [`ToolComponent`](../../tool_component.py) | The abstract methods expose metadata, parameter registration, return metadata, and `await execute(iid, parameters)`. The concrete tools accept value dictionaries. The interaction identifier is supplied by the caller. |
| [`MathTool`](../../tool.py) | Accepts an `expression` using numeric literals, arithmetic operators, and whitelisted `math` constants and functions. Success returns `status` and `value`. Unsupported syntax, nonfinite numbers, exceeded [arithmetic limits](../tool-contract.md#arithmetic-example) and evaluation errors raise `ValueError`. |
| [`EnvironmentTool`](../../active-inference/tool_environment.py) | An omitted or null `action` samples an observation without transitioning. A named action samples a transition and then an observation. Success returns `observation`, `observation_name`, and `valid_actions`. The instance retains state. Unknown action names raise `ValueError`. |
| [`ActiveInferenceTool`](../../active-inference/tool_active_inference.py) | Accepts a zero-based integer `observation` index. Success returns the observation, prior and posterior belief and policy arrays, energy diagnostics, selected action and name, and history. The call updates the instance's beliefs, policy and history and samples an action. A missing observation raises `KeyError`. Booleans, nonintegers and out-of-range indices raise `ValueError` before the state changes. |

Run from the repository root with the additional `active-inference/` import
path when using the agent or environment, as shown in
[local verification](../verification.md). Use the same instance to model a
continuing sequence, or a fresh instance for a new sequence. Both simulation
tools emit diagnostic log records and re-raise failures to the caller.

## Internal data and tooling

- [Active Inference utilities](../../active-inference/active_inference_utils.py)
  provide configuration loading and validation, matrix validation, numerical
  helpers, and monitoring initialization. The [configuration guide](../active-inference.md#tool-calls-and-configuration)
  describes the YAML schema and runtime constructor inputs.
- The [simulation driver](../../active-inference/tool_simulation_active_inference.py)
  orchestrates successive calls and logs structured events. The
  [visualizer](../../active-inference/tool_actinf_visualization.py) reads the
  retained log and writes plots. Use [setup and usage](../active-inference.md#setup-and-usage)
  for working directories and output paths.
- The [evidence stager](../../scripts/stage_manuscript_evidence.py) consumes
  fixed, tracked archive inputs and writes the plot, figure registry and
  a checksum-and-count report used by the [Template build](../verification.md#pinned-template-render).
  It performs file operations on the checkout and does not run the simulation.

These are repository-local entry points. The tool metadata itself does not
expose an HTTP or MCP service.
