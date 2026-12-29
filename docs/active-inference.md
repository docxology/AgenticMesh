# Active Inference model

The example pairs an agent with a simulated environment. Both use Low, Medium,
and High states and observations. The environment accepts the action names
Decrease, Stay, and Increase.

## Setup and usage

From the repository root, create an environment and install the requirements.
The verification used Python 3.14, and CI runs the same interpreter. The
[requirements file](../active-inference/requirements.txt) declares lower
bounds, and [constraints](../active-inference/constraints.txt) records the
resolved versions for the test environment.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r active-inference/requirements.txt -c active-inference/constraints.txt
cd active-inference
../.venv/bin/python tool_simulation_active_inference.py
../.venv/bin/python tool_actinf_visualization.py
```

Run the driver from `active-inference/` so its working-directory-relative
`logs/` destination matches the visualizer's script-relative search. The driver
writes a timestamped newline-delimited JSON log. The visualizer selects the
most recently modified demo log and writes PNGs under
`visualizations/run_<TIMESTAMP>_<SUFFIX>/`. Each invocation has a distinct output
path, including runs started in the same second. The plots include belief evolution and phase
space, policies, energy components, transition counts, exploration and action
diagnostics, and a summary dashboard. Keep the committed January 2025 outputs
when generating fresh examples; they are historical diagnostics from the
pre-PR #17 model implementation (commit `625f131`), not output of the current
code.

Both command-line entry points exit with status 0 after a complete successful
run and status 1 when a simulation fails, no log is found, a log cannot be
parsed, or a requested plot is not produced. `KeyboardInterrupt` exits without
a traceback.

## Tool calls and configuration

| Module | Behavior |
| --- | --- |
| [Agent](../active-inference/tool_active_inference.py) | Loads the bundled YAML configuration, accepts an observation index, returns the belief update, sampled action, energy arrays, and history |
| [Environment](../active-inference/tool_environment.py) | With no action, samples an observation from the current state. With an action, samples a transition and then an observation |
| [Simulation driver](../active-inference/tool_simulation_active_inference.py) | Alternates calls and records structured step events |
| [Visualizer](../active-inference/tool_actinf_visualization.py) | Reads recorded events and creates diagnostic plots |
| [Utilities](../active-inference/active_inference_utils.py) | Configuration loading, matrix validation, normalization, and monitoring helpers |

The bundled [example YAML](../active-inference/agent-active-inference.yaml) is
the runtime model source. `ActiveInferenceUtils.load_configuration` validates
the top-level `model`, `logging`, and `visualization` sections, and
`ActiveInferenceTool()` loads the `model` matrices from that file.

Pass a zero-based integer observation to `execute`. Boolean and floating-point
values are rejected before belief updates. NumPy integer scalars are converted
to Python integers.

To name custom actions, set `model.action_names` to a list of distinct nonblank
strings in the order of the transition matrices, one per action. Without this
field the three-action model retains `Decrease`, `Stay` and `Increase`. Other
sizes use `Action 0`, `Action 1` and so on. The bundled environment accepts
only the three original names. Use a matching environment for a different
action set.

The [agent implementation](../active-inference/tool_active_inference.py)
uses these runtime axes.

| Parameter | Agent contract |
| --- | --- |
| A | Observation-by-state likelihood. Each state column sums to one. |
| B | Next-state-by-current-state-by-action transitions. Each current state and action have a next-state distribution. |
| C | One score per observation. The implementation exponentiates and normalizes these scores to form the preference distribution for the KL divergence. |
| D | Initial distribution over states. |
| E | Initial action prior, supplied by `initial_habits` in the YAML and normalized before use. |

The agent's parameter validator and `ActiveInferenceUtils.validate_matrices`
both enforce the `B[next_state, current_state, action]` layout and the
column-normalized likelihood matrix. The action score combines the preference
KL divergence with predicted-minus-current state entropy. That entropy-change
term is an exploration heuristic that does not use observation model `A`; it is
not the mutual information `I(s;o|a)` (expected information gain). The
per-state `state_energy` output is the negative log joint `-ln P(o|s) - ln P(s)`
used for the exact Bayes belief update `softmax(-state_energy)`, not a scalar
variational free energy. History records beliefs, actions, policy priors, state
energies, and pragmatic values for the toy model.

Use the [local verification](verification.md) for one controlled observation
and the [manuscript](manuscript/README.md) for the interpretation and references.
