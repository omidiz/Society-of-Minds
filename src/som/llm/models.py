"""Which models can be used and what they cost. Contains names of secrets, never secrets."""

import os
import re
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ModelSpec(BaseModel):
    """Stored in the log of every run that uses the model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    """Chat completions address. `{NAME}` is filled from the environment when calling."""
    model: str
    token_variable: str
    neurons_per_million_input: Annotated[float, Field(ge=0)]
    neurons_per_million_output: Annotated[float, Field(ge=0)]
    max_output_tokens: Annotated[int, Field(ge=1)]
    options: dict[str, Any] = {}
    """Sent with every request as they are: temperature, reasoning effort and so on."""

    def neurons(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.neurons_per_million_input
            + output_tokens * self.neurons_per_million_output
        ) / 1_000_000


def load_models(path: Path) -> dict[str, ModelSpec]:
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: ModelSpec.model_validate(spec) for name, spec in content.items()}


def from_environment(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"the environment variable {name} is not set (see .env.example)")
    return value


def fill_url(url: str) -> str:
    return re.sub(r"\{(\w+)\}", lambda found: from_environment(found[1]), url)
