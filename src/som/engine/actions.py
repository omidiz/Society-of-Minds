"""What a character may propose. The engine alone decides whether a proposal happens."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Resource = Literal["food", "wood", "tool", "meal"]
Location = Literal["countryside", "workshop", "square"]
Job = Literal["farmer", "woodcutter", "toolmaker", "cook"]
Quantity = Annotated[int, Field(ge=1, le=100)]


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Move(Proposal):
    kind: Literal["move"] = "move"
    to: Location


class Work(Proposal):
    kind: Literal["work"] = "work"


class ChangeJob(Proposal):
    kind: Literal["change_job"] = "change_job"
    job: Job


class Consume(Proposal):
    kind: Literal["consume"] = "consume"
    resource: Literal["food", "meal"]
    quantity: Quantity


class Trade(Proposal):
    """Leave goods at the market stall in exchange for something else."""

    kind: Literal["trade"] = "trade"
    give: Resource
    give_quantity: Quantity
    want: Resource
    want_quantity: Quantity


class Give(Proposal):
    kind: Literal["give"] = "give"
    to: str
    resource: Resource
    quantity: Quantity


class Talk(Proposal):
    """Talk to one person, or to whoever is around when `to` is empty."""

    kind: Literal["talk"] = "talk"
    to: str | None = None


class Rest(Proposal):
    kind: Literal["rest"] = "rest"


Action = Annotated[
    Move | Work | ChangeJob | Consume | Trade | Give | Talk | Rest, Field(discriminator="kind")
]


class BeliefUpdate(Proposal):
    claim: str
    confidence: Annotated[int, Field(ge=0, le=100)]


class DayPlan(Proposal):
    reason: Annotated[str, Field(max_length=600)]
    actions: Annotated[list[Action], Field(max_length=12)]
    beliefs: list[BeliefUpdate] = []


class Utterance(Proposal):
    text: Annotated[str, Field(min_length=1, max_length=600)]
    shares: list[str] = []
    """Ids of the claims this sentence passes on."""
    beliefs: list[BeliefUpdate] = []
