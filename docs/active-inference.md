# Active Inference model

The example pairs an agent with a simulated environment. Both use Low, Medium,
and High states and observations. The environment accepts the action names
Decrease, Stay, and Increase.

## Setup and usage

From the repository root, create an environment and install the requirements.
The verification used Python 3.14. The [requirements file](../active-inference/requirements.txt)
declares lower bounds.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r active-inference/requirements.txt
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
when generating fresh examples.

## Tool calls and configuration

| Module | Behavior |
| --- | --- |
| [Agent](../active-inference/tool_active_inference.py) | Accepts an observation index, returns the belief update, sampled action, energy arrays, and history |
| [Environment](../active-inference/tool_environment.py) | With no action, samples an observation from the current state. With an action, samples a transition and then an observation |
| [Simulation driver](../active-inference/tool_simulation_active_inference.py) | Alternates calls and records structured step events |
| [Visualizer](../active-inference/tool_actinf_visualization.py) | Reads recorded events and creates diagnostic plots |
| [Utilities](../active-inference/active_inference_utils.py) | Matrix validation, normalization, and a standalone YAML loader |

The default simulation constructs the agent and environment directly, and the
visualizer uses its own defaults. Neither reads the bundled
[example YAML](../active-inference/agent-active-inference.yaml).

The file parses as YAML. The standalone utility `load_configuration` then
rejects it because the required top-level `model` section is missing. The
example puts its dimensions under `simulation.agent`. The loader expects
`model.dimensions` and the top-level `visualization` and `logging` sections.

The [agent implementation](../active-inference/tool_active_inference.py)
uses these runtime axes.

| Parameter | Agent contract |
| --- | --- |
| A | Observation-by-state likelihood. Each state column sums to one. |
| B | Next-state-by-current-state-by-action transitions. Each current state and action have a next-state distribution. |
| C | One score per observation. The implementation exponentiates and normalizes these scores for the preference cross-entropy. |
| D | Initial distribution over states. |
| E | Initial action prior, uniform in the default constructor. |

The utility's separate `validate_matrices` checks the transition sum on the
second axis. The agent's internal parameter validator checks the first axis.
Do not substitute the standalone utility's matrix layout for the agent's
runtime layout. The agent's diagnostic action score combines preference
cross-entropy and predicted-minus-current state entropy. Histories record
beliefs, actions, policy priors and energy diagnostics for the toy model.

Use the [local verification](verification.md) for one controlled observation
and the [manuscript](manuscript/README.md) for the interpretation and references.
