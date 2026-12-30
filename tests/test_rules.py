import random

from helpers import play, small_town
from som.engine.actions import (
    BeliefUpdate,
    ChangeJob,
    Consume,
    Give,
    Move,
    Talk,
    Trade,
    Utterance,
    Work,
)
from som.engine.events import Draft
from som.engine.rules import fall_night, find_partner, record_talk, resolve
from som.engine.state import Belief


def reason(drafts: list[Draft]) -> str:
    assert [d.type for d in drafts] == ["rejected"]
    return drafts[0].data["reason"]


def test_impossible_proposals_are_refused_with_a_reason():
    town = small_town(ali={"food": 1}, sara={})
    assert reason(resolve(town, "ali", Consume(resource="food", quantity=2))) == "not_enough_goods"
    assert reason(resolve(town, "ali", Work())) == "wrong_place"
    assert reason(resolve(town, "ali", Move(to="square"))) == "already_there"
    assert reason(resolve(town, "ali", ChangeJob(job="cook"))) == "wrong_place"
    ghost = Give(to="ghost", resource="food", quantity=1)
    assert reason(resolve(town, "ali", ghost)) == "unknown_person"
    town.agents["sara"].location = "workshop"
    gift = Give(to="sara", resource="food", quantity=1)
    assert reason(resolve(town, "ali", gift)) == "person_not_here"


def test_work_needs_strength_materials_and_nature():
    town = small_town(ali={"wood": 2})
    ali = town.agents["ali"]
    ali.location = "countryside"
    assert reason(resolve(town, "ali", Work())) == "nature_exhausted"

    ali.job, ali.location = "toolmaker", "workshop"
    play(town, resolve(town, "ali", Work()))
    assert (town.held("ali", "wood"), town.held("ali", "tool")) == (0, 1)
    assert reason(resolve(town, "ali", Work())) == "missing_materials"
    ali.energy = 3
    assert reason(resolve(town, "ali", Work())) == "too_tired"


def test_a_tool_helps_and_wears_out():
    town = small_town(ali={"tool": 1})
    town.balances["nature:field"] = {"food": 100}
    town.agents["ali"].location = "countryside"
    town.agents["ali"].energy = 100
    for _ in range(town.rules.tool_uses):
        play(town, resolve(town, "ali", Work()))
    assert town.held("ali", "food") == 7 * town.rules.tool_uses
    assert town.held("ali", "tool") == 0
    play(town, resolve(town, "ali", Work()))
    assert town.held("ali", "food") == 7 * town.rules.tool_uses + 5


def test_eating_never_exceeds_full_energy():
    town = small_town(ali={"meal": 5})
    play(town, resolve(town, "ali", Consume(resource="meal", quantity=5)))
    assert town.agents["ali"].energy == 100


def test_matching_offers_trade_at_the_posted_price():
    town = small_town(ali={"food": 10}, sara={"wood": 10})
    play(
        town,
        resolve(town, "ali", Trade(give="food", give_quantity=4, want="wood", want_quantity=2)),
    )
    assert town.held("ali", "food") == 6  # the goods are at the stall
    play(
        town,
        resolve(town, "sara", Trade(give="wood", give_quantity=5, want="food", want_quantity=4)),
    )
    assert (town.held("ali", "wood"), town.held("sara", "food")) == (2, 4)
    assert town.held("sara", "wood") == 8  # paid the stall's price and got the rest back
    assert town.offers == {}
    assert town.agents["ali"].trust["sara"] == 53


def test_an_offer_can_be_filled_in_parts():
    town = small_town(ali={"food": 6}, sara={"wood": 9}, reza={"wood": 9})
    play(
        town,
        resolve(town, "ali", Trade(give="food", give_quantity=6, want="wood", want_quantity=6)),
    )
    for buyer in ("sara", "reza"):
        want = Trade(give="wood", give_quantity=2, want="food", want_quantity=2)
        play(town, resolve(town, buyer, want))
    assert town.held("ali", "wood") == 4
    assert town.offers["o1"].give_left == 2


def test_prices_that_do_not_meet_do_not_trade_and_expire_with_a_refund():
    town = small_town(ali={"food": 4, "wood": 2}, sara={"wood": 6})
    greedy = Trade(give="food", give_quantity=1, want="wood", want_quantity=3)
    play(town, resolve(town, "ali", greedy))
    fair = Trade(give="wood", give_quantity=1, want="food", want_quantity=1)
    play(town, resolve(town, "sara", fair))
    assert len(town.offers) == 2

    play(town, fall_night(town), phase=7)
    assert len(town.offers) == 2
    town.day = 2
    play(town, fall_night(town), phase=7)
    assert town.offers == {}
    assert town.held("ali", "food") == 4


def test_a_night_without_firewood_costs_more():
    town = small_town(ali={"wood": 1}, sara={})
    play(town, fall_night(town), phase=7)
    assert town.agents["ali"].energy == 50 - 22
    assert town.agents["sara"].energy == 50 - 32
    assert town.held("ali", "wood") == 0


def test_people_can_only_pass_on_and_judge_news_they_have_heard():
    town = small_town(ali={}, sara={})
    town.claims = {"flood": "...", "secret": "..."}
    town.agents["ali"].beliefs["flood"] = Belief(confidence=80, heard_day=1)
    lines = [
        ("ali", Utterance(text="...", shares=["flood", "secret"])),
        (
            "sara",
            Utterance(
                text="...",
                beliefs=[
                    BeliefUpdate(claim="flood", confidence=60),
                    BeliefUpdate(claim="secret", confidence=90),
                ],
            ),
        ),
    ]
    play(town, record_talk(town, "ali", "sara", lines))
    assert set(town.agents["sara"].beliefs) == {"flood"}
    assert town.agents["sara"].beliefs["flood"].confidence == 60
    assert town.agents["sara"].beliefs["flood"].source == "ali"


def test_finding_someone_to_talk_to():
    town = small_town(ali={}, sara={}, reza={})
    dice = random.Random(0)
    assert find_partner(town, "ali", Talk(to="sara"), 1, dice) == "sara"
    assert find_partner(town, "ali", Talk(), 1, dice) in {"sara", "reza"}

    town.agents["sara"].last_talk = (1, 1)
    busy = find_partner(town, "ali", Talk(to="sara"), 1, dice)
    assert isinstance(busy, Draft) and busy.data["reason"] == "already_in_conversation"
    assert find_partner(town, "ali", Talk(to="sara"), 2, dice) == "sara"

    town.conversations_today = town.rules.conversations_per_day
    late = find_partner(town, "ali", Talk(), 2, dice)
    assert isinstance(late, Draft) and late.data["reason"] == "no_more_conversations_today"
