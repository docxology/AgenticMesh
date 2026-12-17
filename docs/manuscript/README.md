# AgenticMesh manuscript

The ordered sections describe the tool interface, the synthetic model, its
checked initial calculation, and the archived diagnostic evidence.
`config.yaml`, `preamble.md`, and `references.bib` supply the render
configuration and citations.

Follow [local verification and the pinned render](../verification.md) to stage
the [historical log](../../active-inference/logs/active_inference_demo_20250129_165711.json)
and [belief plot](../../active-inference/visualizations/run_20250129_165717/belief_evolution.png).
The [staging script](../../scripts/stage_manuscript_evidence.py) copies the
tracked plot to `output/figures/archived-belief-evolution.png`, writes its
figure registry, and records the checksum and archive paths. A fresh
checkout needs this step before PDF or HTML rendering. Staging uses the
frozen archive and does not run a new simulation.
