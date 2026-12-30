"""Nothing may appear from nowhere, whatever the minds propose."""

from collections import Counter

from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import persona, simulate
from som.agents.observation import Conversation, Observation
from som.agents.policy import Decision
from som.engine.actions import (
    ChangeJob,
    Consume,
    DayPlan,
    Give,
    Move,
    Rest,
    Talk,
    Trade,
    Utterance,
    Work,
)
from som.engine.events import SOURCE
from som.experiments.runner import RunHeader, Simulation, rebuild
from som.experiments.scenario import Scenario

PEOPLE = ["ali", "reza", "sara"]
goods = st.sampled_from(["food", "wood", "tool", "meal"])
quantity = st.integers(1, 12)
actions = st.one_of(
    st.builds(Move, to=st.sampled_from(["countryside", "workshop", "square"])),
    st.builds(Work),
    st.builds(ChangeJob, job=st.sampled_from(["farmer", "woodcutter", "toolmaker", "cook"])),
    st.builds(Consume, resource=st.sampled_from(["food", "meal"]), quantity=quantity),
    st.builds(Trade, give=goods, give_quantity=quantity, want=goods, want_quantity=quantity),
    st.builds(Give, to=st.sampled_from([*PEOPLE, "ghost"]), resource=goods, quantity=quantity),
    st.builds(Talk, to=st.sampled_from([None, *PEOPLE])),
    st.builds(Rest),
)
DAYS = 4
plans = st.lists(
    st.lists(actions, min_size=6, max_size=6),
    min_size=DAYS * len(PEOPLE),
    max_size=DAYS * len(PEOPLE),
)


class Erratic:
    """A mind that proposes whatever the test generated."""

    def __init__(self, plans: list) -> None:
        self._plans = iter(plans)

    def plan_day(self, seen: Observation) -> Decision[DayPlan]:
        return Decision(DayPlan(reason="-", actions=next(self._plans)))

    def speak(self, seen: Observation, conversation: Conversation) -> Decision[Utterance]:
        return Decision(Utterance(text="-"))


def erratic_town(plans: list) -> Simulation:
    scenario = Scenario(
        name="erratic",
        days=DAYS,
        characters=PEOPLE,
        starting_goods={"food": 10, "wood": 10, "tool": 1, "meal": 2},
    )
    jobs = ("farmer", "toolmaker", "cook")
    people = [persona(who, job) for who, job in zip(PEOPLE, jobs, strict=True)]
    return simulate(
        RunHeader(seed=1, mind="test", scenario=scenario, personas=people), Erratic(plans)
    )


@settings(max_examples=150, deadline=None)
@given(plans)
def test_goods_are_conserved_and_the_log_explains_everything(plans):
    simulation = erratic_town(plans)
    state = simulation.state

    totals = Counter()
    for account, held in state.balances.items():
        for resource, amount in held.items():
            totals[resource] += amount
            assert amount >= 0 or account == SOURCE
    assert all(total == 0 for total in totals.values())

    for event in simulation.log:
        if any(t.origin == SOURCE for t in event.transfers):
            assert event.type in {"genesis", "day_started", "worked"}
            if event.type == "worked":  # crafted goods must have used something up
                assert any(t.target == "sink" for t in event.transfers)

    assert all(0 <= agent.energy <= 100 for agent in state.agents.values())
    assert all(0 <= t <= 100 for a in state.agents.values() for t in a.trust.values())
    # Goods waiting at a stall match the open offers exactly.
    for account, held in state.balances.items():
        if account.startswith("offer:"):
            offer = state.offers.get(account.removeprefix("offer:"))
            assert sum(held.values()) == (offer.give_left if offer else 0)

    assert rebuild(simulation.header, simulation.log) == state
