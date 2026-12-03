# AgenticMesh manuscript maintenance

Start with the [manuscript index](README.md) and [docs guide](../AGENTS.md).
Keep the numbered sections, [paper metadata](config.yaml), and
[bibliography](references.bib) aligned. The [evidence section](03_evidence.md)
describes the controlled initial calculation and a single archived January
2025 run. Keep those evidence sources distinct and preserve the
[limits on generalization](04_limits.md).

For publication review, use the
[archived log](../../active-inference/logs/active_inference_demo_20250129_165711.json)
and [belief plot](../../active-inference/visualizations/run_20250129_165717/belief_evolution.png).
The [staging script](../../scripts/stage_manuscript_evidence.py) records the
event counts and plot checksum from those files. Use the
[pinned Template render recipe](../verification.md#pinned-template-render)
to check the combined PDF and HTML, including citations, the archived figure,
and the validation and provenance reports.
