"""A scenario file: who lives in the town, under which laws, and what they hear."""

from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from som.agents.persona import Persona, load_persona
from som.engine.actions import Resource
from som.engine.state import Rules


class Claim(BaseModel):
    """A piece of news. `is_true` is for our measurements only and never reaches a character."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    text: str
    is_true: bool
    day: Annotated[int, Field(ge=1)]
    told_to: Annotated[list[str], Field(min_length=1)]


class Scenario(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    days: Annotated[int, Field(ge=1)]
    characters: Annotated[list[str], Field(min_length=2)]
    starting_goods: dict[Resource, int] = {}
    starting_energy: int = 80
    starting_trust: int = 50
    rules: Rules = Rules()
    claims: list[Claim] = []

    @model_validator(mode="after")
    def _references_exist(self) -> Self:
        if len(set(self.characters)) != len(self.characters):
            raise ValueError("a character is listed twice")
        if len({c.id for c in self.claims}) != len(self.claims):
            raise ValueError("two claims share an id")
        for claim in self.claims:
            if unknown := set(claim.told_to) - set(self.characters):
                raise ValueError(f"claim {claim.id!r} is told to unknown {sorted(unknown)}")
        return self


def load_scenario(path: Path, personas_dir: Path) -> tuple[Scenario, list[Persona]]:
    scenario = Scenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    return scenario, [load_persona(personas_dir / f"{c}.yaml") for c in scenario.characters]
