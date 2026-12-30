import json

import pytest

from helpers import simulate, town_header
from som.agents.llm_policy import LanguageModelPolicy
from som.agents.rule_based import RuleBasedPolicy
from som.engine.events import log_hash
from som.llm.providers.fake import FakeProvider
from som.story import tell


def fingerprint(name: str, seed: int, fake: bool = False) -> str:
    header = town_header(name, seed, days=10)
    policy = LanguageModelPolicy(FakeProvider(seed)) if fake else RuleBasedPolicy(seed)
    return log_hash(header, simulate(header, policy).log)


@pytest.mark.parametrize("fake", [False, True])
def test_the_same_seed_gives_the_same_run(fake):
    assert fingerprint("rumour", 7, fake) == fingerprint("rumour", 7, fake)


def test_another_seed_gives_another_run():
    header = town_header("baseline", 7, days=10)
    one = simulate(header, RuleBasedPolicy(7)).log
    other = simulate(town_header("baseline", 8, days=10), RuleBasedPolicy(8)).log
    assert one != other


@pytest.mark.parametrize("seed", range(1, 6))
def test_eight_people_get_through_a_month(seed):
    header = town_header("baseline", seed)
    simulation = simulate(header, RuleBasedPolicy(seed))
    log = simulation.log
    assert len(simulation.state.agents) == 8
    assert log[-1].day == 30

    # Hard days are fine; nobody may be stuck at the bottom.
    energy = {who: header.scenario.starting_energy for who in simulation.state.agents}
    collapsed = dict.fromkeys(energy, 0)
    for event in log:
        for who, delta in event.energy.items():
            energy[who] += delta
        if event.type == "night_fell":
            for who, left in energy.items():
                collapsed[who] = collapsed[who] + 1 if left == 0 else 0
                assert collapsed[who] < 3, f"{who} cannot recover"

    assert sum(e.type == "trade_settled" for e in log) >= 30
    assert {e.data["job"] for e in log if e.type == "worked"} == {
        "farmer",
        "woodcutter",
        "toolmaker",
        "cook",
    }


def test_nothing_differs_before_the_rumour_starts():
    policy = RuleBasedPolicy(7)
    calm = simulate(town_header("baseline"), policy).log
    rumour = simulate(town_header("rumour"), policy).log
    assert [e for e in calm if e.day < 5] == [e for e in rumour if e.day < 5]
    heard = {a for e in rumour if e.type == "belief_changed" for a in e.agents}
    assert len(heard) > 1


def test_every_kind_of_event_can_be_told():
    header = town_header("rumour")
    log = simulate(header, RuleBasedPolicy(7)).log
    story = list(tell(header, log))
    assert sum("— روز" in line for line in story) == 30
    assert not any("field-blight" in line for line in story)


def test_the_log_is_plain_json():
    header = town_header("rumour", days=6)
    for event in simulate(header, RuleBasedPolicy(7)).log:
        assert json.loads(event.model_dump_json())["type"] == event.type
