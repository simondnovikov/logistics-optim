# logistics-optim

Analytic logistics optimization models.

Each model lives under `src/logistics_optim/models/<model_name>/` and follows
the same pattern:

- **Inputs** are validated with a [Pydantic](https://docs.pydantic.dev/) model.
- **Computation** operates on and returns [pandas](https://pandas.pydata.org/)
  `DataFrame`/`Series` objects.
- **Charts** are generated with [matplotlib](https://matplotlib.org/).

This package is the analytic counterpart to a private Monte Carlo simulation
suite and website (not part of this repo) that explains each model, validates
the simulation against these analytic results, and hosts a chatbot for model
selection guidance.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```
