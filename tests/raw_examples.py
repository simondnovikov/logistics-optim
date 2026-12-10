"""One valid raw input per model, keyed by model name: each model's own
`SPEC.example`."""

from pydantic import BaseModel

from logistics_optim.registry import list_models

RAW_EXAMPLES: dict[str, BaseModel] = {spec.name: spec.example for spec in list_models()}
