# logistics-optim

Analytic logistics optimization models.

Each model lives under `src/logistics_optim/models/<model_name>/` and follows
the same pattern:

- **Inputs** are validated with a [Pydantic](https://docs.pydantic.dev/) model.
- **Computation** operates on and returns [pandas](https://pandas.pydata.org/)
  `DataFrame`/`Series` objects.
- **Charts** are generated with [matplotlib](https://matplotlib.org/).

## Versioning

Releases are git tags `vX.Y.Z` on `main`, matching `version` in
`pyproject.toml`. The minor version goes up when a model or public function is
added, the patch version for fixes. The package is not on PyPI; install a
tagged version straight from git:

```bash
uv add "logistics-optim @ git+https://github.com/simondnovikov/logistics-optim@<tag>"
```

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```
