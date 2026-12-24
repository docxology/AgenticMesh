# AgenticMesh — canonical backlog

Open, owner-local work only. Completed work is recorded in Git history; the
[verification guide](verification.md) describes reproducible checks.

## Status

No items from the 2026-11-10 review remain open. Items AM-01 through AM-05 and
AM-07 were resolved by commit `1ccf968` (PR #17). AM-06 was resolved by
documenting the working-directory requirement in
[Active Inference model](active-inference.md#setup-and-usage), and AM-08 was
resolved by aligning the documented interpreter and CI on Python 3.14.

| Item | Resolution |
| --- | --- |
| AM-01 | Replaced `eval` with the restricted AST evaluator in [`tool.py`](../tool.py); covered by `tests/test_math_tool.py`. |
| AM-02 | Made `habit_matrix` optional with a uniform default in [`tool_active_inference.py`](../active-inference/tool_active_inference.py). |
| AM-03 | Implemented the pragmatic term as the documented observation KL divergence. |
| AM-04 | Loaded and validated the bundled YAML in [`tool_active_inference.py`](../active-inference/tool_active_inference.py) and [`active_inference_utils.py`](../active-inference/active_inference_utils.py). |
| AM-05 | Returned nonzero exit status on simulation and visualization failures. |
| AM-06 | Documented running the driver from `active-inference/` so its log directory matches the visualizer. |
| AM-07 | Corrected the `ToolComponent.execute` parameter annotation in [`tool_component.py`](../tool_component.py). |
| AM-08 | Aligned the documented interpreter with CI on Python 3.14 in [local verification](verification.md) and [`.github/workflows/tests.yml`](../.github/workflows/tests.yml). |

Add new items above this table as they are accepted. Reference existing paths
only.
