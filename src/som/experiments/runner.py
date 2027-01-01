"""Runs a scenario day by day and writes everything that happens to the log."""

from collections.abc import Iterable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from som.agents.observation import Conversation, Line, describe, observe
from som.agents.persona import Persona
from som.agents.policy import Policy
from som.engine import rules as town
from som.engine.actions import Talk, Utterance
from som.engine.clock import rng
from som.engine.events import SOURCE, Draft, Event, Transfer, log_hash
from som.engine.state import AgentState, TownState, apply
from som.experiments.scenario import Scenario
from som.llm.models import ModelSpec
from som.storage.base import EventStore

LOG_VERSION = 2
FIRST_PLACE = "square"


class RunHeader(BaseModel):
    """Everything needed to understand a log on its own."""

    model_config = ConfigDict(frozen=True)

    version: Literal[2] = LOG_VERSION
    seed: int
    mind: str
    model: ModelSpec | None = None
    scenario: Scenario
    personas: list[Persona]


def initial_state(header: RunHeader) -> TownState:
    everyone = [p.id for p in header.personas]
    return TownState(
        rules=header.scenario.rules,
        agents={
            p.id: AgentState(
                job=p.job,
                location=FIRST_PLACE,
                energy=header.scenario.starting_energy,
                trust={o: header.scenario.starting_trust for o in everyone if o != p.id},
            )
            for p in header.personas
        },
    )


def rebuild(header: RunHeader, events: Iterable[Event]) -> TownState:
    """The state of the town after `events`, computed from the log alone."""
    state = initial_state(header)
    for event in events:
        apply(state, event)
    return state


class Simulation:
    def __init__(
        self, header: RunHeader, policy: Policy, stores: Sequence[EventStore] = ()
    ) -> None:
        self.header = header
        self.state = initial_state(header)
        self.log: list[Event] = []
        self._personas = {p.id: p for p in header.personas}
        self._policy = policy
        self._stores = stores

    def run(self) -> None:
        self._record(self._genesis())
        for day in range(1, self.header.scenario.days + 1):
            self._live_through(day)
            for store in self._stores:
                store.flush()
        fingerprint = log_hash(self.header, self.log)
        for store in self._stores:
            store.finish(fingerprint)

    def _record(self, draft: Draft, day: int = 0, phase: int = 0) -> None:
        event = Event(seq=len(self.log), day=day, phase=phase, **draft.model_dump())
        apply(self.state, event)
        self.log.append(event)
        for store in self._stores:
            store.append(event)

    def _genesis(self) -> Draft:
        scenario = self.header.scenario
        gifts = [
            Transfer(origin=SOURCE, target=who, resource=resource, quantity=quantity)
            for who in sorted(self._personas)
            for resource, quantity in sorted(scenario.starting_goods.items())
            if quantity
        ]
        land = [
            Transfer(
                origin=SOURCE,
                target=town.nature_account(name),
                resource=nature.resource,
                quantity=nature.initial,
            )
            for name, nature in sorted(scenario.rules.nature.items())
        ]
        return Draft(type="genesis", transfers=gifts + land)

    def _live_through(self, day: int) -> None:
        self._record(town.start_day(self.state), day)
        for claim in self.header.scenario.claims:
            if claim.day == day:
                for who in claim.told_to:
                    data = {"claim": claim.id, "text": claim.text}
                    self._record(Draft(type="claim_introduced", agents=[who], data=data), day)

        # Everyone decides from the same morning, before anyone acts.
        seen = {
            who: observe(self.state, self._personas, who, self.log)
            for who in sorted(self._personas)
        }
        decisions = {who: self._policy.plan_day(view) for who, view in seen.items()}
        for who, decision in decisions.items():
            data = {
                "plan": decision.value.model_dump(mode="json"),
                "origin": decision.origin,
                "attempts": decision.attempts,
            }
            self._record(Draft(type="plan_made", agents=[who], data=data), day)
            for belief in decision.value.beliefs:
                if belief.claim in self.state.agents[who].beliefs:
                    self._record(town.belief_changed(who, belief), day)

        for phase in range(1, self.header.scenario.rules.phases_per_day + 1):
            order = sorted(self._personas)
            rng(self.header.seed, "order", day, phase).shuffle(order)
            due = [
                (who, plan.actions[phase - 1])
                for who in order
                if len((plan := decisions[who].value).actions) >= phase
            ]
            # People leave at the end of a phase, so nobody walks out of a conversation.
            for who, action in sorted(due, key=lambda item: item[1].kind == "move"):
                if isinstance(action, Talk):
                    self._talk(who, action, day, phase)
                else:
                    for draft in town.resolve(self.state, who, action):
                        self._record(draft, day, phase)

        night = self.header.scenario.rules.phases_per_day + 1
        for draft in town.fall_night(self.state):
            self._record(draft, day, night)

    def _talk(self, who: str, action: Talk, day: int, phase: int) -> None:
        dice = rng(self.header.seed, "partner", who, day, phase)
        partner = town.find_partner(self.state, who, action, phase, dice)
        if isinstance(partner, Draft):
            self._record(partner, day, phase)
            return

        lines: list[tuple[str, Utterance]] = []
        # Speakers react to each other's news before it is recorded, so talk on a copy.
        now = {"phase": phase}
        scratch = self.state.model_copy(deep=True, update=now)
        speaker, listener = who, partner
        origins = []
        for _ in range(scratch.rules.turns_per_conversation):
            view = observe(scratch, self._personas, speaker, self.log)
            conversation = Conversation(
                partner=describe(scratch, self._personas, listener),
                lines=[Line(speaker=s, text=u.text, shares=u.shares) for s, u in lines],
            )
            decision = self._policy.speak(view, conversation)
            origins.append({"origin": decision.origin, "attempts": decision.attempts})
            lines.append((speaker, decision.value))
            scratch = self.state.model_copy(deep=True, update=now)
            for draft in town.record_talk(scratch, who, partner, lines):
                apply(scratch, Event(seq=-1, day=day, phase=phase, **draft.model_dump()))
            speaker, listener = listener, speaker

        talk, *beliefs = town.record_talk(self.state, who, partner, lines)
        self._record(talk.model_copy(update={"data": talk.data | {"calls": origins}}), day, phase)
        for draft in beliefs:
            self._record(draft, day, phase)
