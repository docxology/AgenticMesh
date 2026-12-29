# Versioning and releases

`AgenticMesh` uses calendar versioning (`YYYY.MM.DD[.N]`). The version
must agree in `pyproject.toml`, the package `__version__` when present,
`CITATION.cff`, and the newest numbered `CHANGELOG.md` heading.

The candidate version is `2026.12.29`.

Before release: regenerate derived docs, run tests, add release notes under
`docs/releases/`, and tag only with maintainer authorization. Never move or
delete tags or minted DOIs.

Keep the release date with the corresponding historical version. Replace the
planned marker and set `date-released` in `CITATION.cff` when the version ships.
