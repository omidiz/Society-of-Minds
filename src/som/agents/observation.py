"""What one character is allowed to know.

Everything a policy or a model sees passes through here. Other people's goods, beliefs and
energy stay out, and so does whether a claim is true.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict

from som.agents.persona import Persona
from som.engine.actions import Job, Location, Resource
from som.engine.events import Event
from som.engine.state import Rules, TownState

EXHAUSTED = 20
"""Below this energy, others can see that someone is worn out."""


class Fragment(BaseModel):
    model_config = ConfigDict(frozen=True)


class KnownClaim(Fragment):
    id: str
    text: str
    heard_from: str | None
    heard_day: int
    my_confidence: int | None


class PersonHere(Fragment):
    id: str
    name: str
    job: Job
    looks_exhausted: bool


class OpenOffer(Fragment):
    owner: str
    give: Resource
    give_quantity: int
    want: Resource
    want_quantity: int


class Observation(Fragment):
    me: Persona
    day: int
    phase: int
    location: Location
    job: Job
    energy: int
    goods: dict[Resource, int]
    trust: dict[str, int]
    people_here: list[PersonHere]
    offers_here: list[OpenOffer]
    claims: list[KnownClaim]
    yesterday: list[dict[str, Any]]
    rules: Rules


class Line(Fragment):
    speaker: str
    text: str
    shares: list[str] = []


class Conversation(Fragment):
    partner: PersonHere
    lines: list[Line]


def observe(
    state: TownState, personas: dict[str, Persona], who: str, log: list[Event]
) -> Observation:
    me = state.agents[who]
    return Observation(
        me=personas[who],
        day=state.day,
        phase=state.phase,
        location=me.location,
        job=me.job,
        energy=me.energy,
        goods={r: q for r, q in sorted(state.balances.get(who, {}).items()) if q},
        trust=dict(sorted(me.trust.items())),
        people_here=[
            describe(state, personas, other) for other in state.at(me.location) if other != who
        ],
        offers_here=[
            OpenOffer(
                owner=o.owner,
                give=o.give,
                give_quantity=o.give_left,
                want=o.want,
                want_quantity=o.want_left,
            )
            for o in state.offers.values()
            if me.location == "square"
        ],
        claims=[
            KnownClaim(
                id=claim,
                text=state.claims[claim],
                heard_from=belief.source,
                heard_day=belief.heard_day,
                my_confidence=belief.confidence,
            )
            for claim, belief in sorted(me.beliefs.items())
        ],
        yesterday=_yesterday(state, who, log),
        rules=state.rules,
    )


def describe(state: TownState, personas: dict[str, Persona], who: str) -> PersonHere:
    return PersonHere(
        id=who,
        name=personas[who].name.fa,
        job=state.agents[who].job,
        looks_exhausted=state.agents[who].energy < EXHAUSTED,
    )


def _yesterday(state: TownState, who: str, log: list[Event]) -> list[dict[str, Any]]:
    """The character's own outcomes from the day before, oldest first."""
    outcomes = []
    for event in reversed(log):
        if event.day < state.day - 1:
            break
        if event.day == state.day - 1 and who in event.agents:
            outcomes += _outcome(event, who)
    return outcomes[::-1]


def _outcome(event: Event, who: str) -> list[dict[str, Any]]:
    others = [a for a in event.agents if a != who]
    match event.type:
        case "worked" | "trade_settled" | "gave":
            goods: dict[str, int] = {}
            for t in event.transfers:
                # Goods left at a stall belong to their owner, so report what changed hands.
                if t.target == who:
                    goods[t.resource] = goods.get(t.resource, 0) + t.quantity
                elif t.origin == who or event.type == "trade_settled":
                    goods[t.resource] = goods.get(t.resource, 0) - t.quantity
            return [{"what": event.type, "with": others, "goods": goods}]
        case "rejected":
            return [{"what": "rejected", **event.data}]
        case "talked":
            return [{"what": "talked", "with": others}]
        case "night_fell" if who in event.data["cold"]:
            return [{"what": "cold_night"}]
        case _:
            return []
