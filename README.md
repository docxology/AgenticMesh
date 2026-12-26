# AgenticMesh

Two layers: a small, explicit contract for tools that an agent can call, and a worked Active Inference agent built on top of it.

![AgenticMesh Architecture Overview](docs/assets/architecture-overview.svg)

Start with the [documentation index](docs/README.md) for local setup,
tool contracts, the synthetic Active Inference model, and the
[manuscript](docs/manuscript/README.md).

The repository includes a dated synthetic run and diagnostic figures from the
January 2025 implementation (commit `625f131`), retained as historical
diagnostics from before the PR #17 model fixes. The arithmetic example accepts
trusted expressions, and the Active Inference demo acts within its local
simulated environment.

Cite the software using [CITATION.cff](CITATION.cff).

## Repository standard

- License: see [LICENSE](LICENSE).
- Install/run: `uv sync --locked --extra dev`, then `uv run --no-sync pytest -q`.
- Tests: run the repository test suite (`uv run --no-sync pytest -q`).


See [CHANGELOG.md](CHANGELOG.md) for release history.
