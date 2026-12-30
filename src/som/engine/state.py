"""The state of the town, and how one event changes it."""

from typing import Any

from pydantic import BaseModel, ConfigDict

from som.engine.actions import Job, Location, Resource
from som.engine.events import SOURCE, Event


class Recipe(BaseModel):
    """What one shift turns into what. Raw goods come from `nature`, crafted goods from inputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    place: Location
    output: Resource
    quantity: int
    inputs: dict[Resource, int] = {}
    nature: str | None = None
    tool_bonus: int = 0


class Nature(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    resource: Resource
    initial: int
    regrowth: int
    capacity: int


class Rules(BaseModel):
    """The laws of the town. A scenario may override any of them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phases_per_day: int = 6
    conversations_per_day: int = 3
    turns_per_conversation: int = 4
    max_energy: int = 100
    work_energy: int = 8
    rest_energy: int = 4
    night_energy: int = 22
    cold_energy: int = 10
    """Extra energy lost on a night without firewood."""
    nourishment: dict[Resource, int] = {"food": 15, "meal": 25}
    tool_uses: int = 6
    offer_days: int = 2
    trust_from_trade: int = 3
    trust_from_gift: int = 6
    trust_from_talk: int = 1
    nature: dict[str, Nature] = {
        "field": Nature(resource="food", initial=120, regrowth=30, capacity=160),
        "forest": Nature(resource="wood", initial=120, regrowth=20, capacity=160),
    }
    recipes: dict[Job, Recipe] = {
        "farmer": Recipe(
            place="countryside", output="food", quantity=5, nature="field", tool_bonus=2
        ),
        "woodcutter": Recipe(
            place="countryside", output="wood", quantity=5, nature="forest", tool_bonus=2
        ),
        "toolmaker": Recipe(place="workshop", output="tool", quantity=1, inputs={"wood": 2}),
        "cook": Recipe(place="workshop", output="meal", quantity=3, inputs={"food": 2, "wood": 1}),
    }


class Belief(BaseModel):
    confidence: int | None = None
    """None until the character has made up its mind."""
    source: str | None = None
    heard_day: int


class AgentState(BaseModel):
    job: Job
    location: Location
    energy: int
    tool_wear: int = 0
    trust: dict[str, int] = {}
    beliefs: dict[str, Belief] = {}
    last_talk: tuple[int, int] | None = None


class Offer(BaseModel):
    owner: str
    give: Resource
    give_left: int
    want: Resource
    want_left: int
    price: tuple[int, int]
    """The posted terms: this many given for this many wanted."""
    day: int


class TownState(BaseModel):
    rules: Rules
    day: int = 0
    phase: int = 0
    agents: dict[str, AgentState]
    balances: dict[str, dict[Resource, int]] = {}
    claims: dict[str, str] = {}
    """Text of every claim in circulation. Whether it is true is deliberately not known here."""
    offers: dict[str, Offer] = {}
    offers_posted: int = 0
    conversations_today: int = 0

    def held(self, account: str, resource: Resource) -> int:
        return self.balances.get(account, {}).get(resource, 0)

    def at(self, location: Location) -> list[str]:
        return sorted(a for a, s in self.agents.items() if s.location == location)


def apply(state: TownState, event: Event) -> None:
    """Change `state` by one event. Nothing else in the project may change it."""
    state.day, state.phase = event.day, event.phase
    for t in event.transfers:
        _add(state, t.origin, t.resource, -t.quantity)
        _add(state, t.target, t.resource, t.quantity)
    for agent, delta in event.energy.items():
        state.agents[agent].energy += delta
    for change in event.trust:
        state.agents[change.who].trust[change.toward] += change.delta
    _apply_details(state, event, event.data)


def _add(state: TownState, account: str, resource: Resource, delta: int) -> None:
    balance = state.held(account, resource) + delta
    if balance < 0 and account != SOURCE:
        raise ValueError(f"{account} would hold {balance} {resource}")
    state.balances.setdefault(account, {})[resource] = balance


def _apply_details(state: TownState, event: Event, data: dict[str, Any]) -> None:
    match event.type:
        case "day_started":
            state.conversations_today = 0
        case "claim_introduced":
            state.claims[data["claim"]] = data["text"]
            _hear(state, event, event.agents[0], data["claim"], None)
        case "belief_changed":
            belief = state.agents[event.agents[0]].beliefs[data["claim"]]
            belief.confidence = data["confidence"]
        case "moved":
            state.agents[event.agents[0]].location = data["to"]
        case "job_changed":
            state.agents[event.agents[0]].job = data["job"]
        case "worked":
            state.agents[event.agents[0]].tool_wear = data["tool_wear"]
        case "offer_posted":
            state.offers_posted += 1
            state.offers[data["offer"]] = Offer(
                owner=event.agents[0],
                give=data["give"],
                give_left=data["give_quantity"],
                want=data["want"],
                want_left=data["want_quantity"],
                price=(data["give_quantity"], data["want_quantity"]),
                day=event.day,
            )
        case "trade_settled":
            for offer_id, (given, received) in data["fills"].items():
                offer = state.offers[offer_id]
                offer.give_left -= given
                offer.want_left = max(0, offer.want_left - received)
        case "offer_closed":
            del state.offers[data["offer"]]
        case "talked":
            state.conversations_today += 1
            for agent in event.agents:
                state.agents[agent].last_talk = (event.day, event.phase)
            for line in data["lines"]:
                listener = next(a for a in event.agents if a != line["speaker"])
                for claim in line["shares"]:
                    _hear(state, event, listener, claim, line["speaker"])


def _hear(state: TownState, event: Event, who: str, claim: str, source: str | None) -> None:
    state.agents[who].beliefs.setdefault(claim, Belief(source=source, heard_day=event.day))
