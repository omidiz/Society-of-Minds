"""Who a character is. This card never changes during a run."""

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field

from som.engine.actions import Job

Trait = Annotated[int, Field(ge=0, le=100)]


class Name(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fa: str
    en: str


class Traits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sociability: Trait
    generosity: Trait
    ambition: Trait
    skepticism: Trait


class Persona(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Annotated[str, Field(pattern=r"^[a-z]+$")]
    name: Name
    age: int
    job: Job
    traits: Traits
    goal: str
    background: str
    likes: str
    dislikes: str
    speech: str


def load_persona(path: Path) -> Persona:
    persona = Persona.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if persona.id != path.stem:
        raise ValueError(f"{path}: id is {persona.id!r}, but the file name says {path.stem!r}")
    return persona
