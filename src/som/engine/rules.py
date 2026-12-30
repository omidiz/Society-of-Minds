"""Decides what a proposal leads to. Pure: reads the state, returns events, changes nothing."""

import random

from som.engine.actions import (
    BeliefUpdate,
    ChangeJob,
    Consume,
    Give,
    Move,
    Rest,
    Talk,
    Trade,
    Utterance,
    Work,
)
from som.engine.events import SINK, SOURCE, Draft, Transfer, TrustChange
from som.engine.state import Offer, TownState


def nature_account(name: str) -> str:
    return f"nature:{name}"


def offer_account(offer_id: str) -> str:
    return f"offer:{offer_id}"


def rejected(agent: str, action: str, reason: str) -> Draft:
    return Draft(type="rejected", agents=[agent], data={"action": action, "reason": reason})


def resolve(
    state: TownState,
    agent: str,
    action: Move | Work | ChangeJob | Consume | Trade | Give | Rest,
) -> list[Draft]:
    """Turn any proposal except talking into events. A refusal is an event too."""
    match action:
        case Move():
            return [_move(state, agent, action)]
        case Work():
            return [_work(state, agent)]
        case ChangeJob():
            return [_change_job(state, agent, action)]
        case Consume():
            return [_consume(state, agent, action)]
        case Trade():
            return _trade(state, agent, action)
        case Give():
            return [_give(state, agent, action)]
        case Rest():
            gain = _energy_gain(state, agent, state.rules.rest_energy)
            return [Draft(type="rested", agents=[agent], energy={agent: gain})]


def _energy_gain(state: TownState, agent: str, amount: int) -> int:
    return min(amount, state.rules.max_energy - state.agents[agent].energy)


def _trust(state: TownState, who: str, toward: str, amount: int) -> TrustChange:
    current = state.agents[who].trust[toward]
    return TrustChange(who=who, toward=toward, delta=min(100, current + amount) - current)


def _move(state: TownState, agent: str, action: Move) -> Draft:
    origin = state.agents[agent].location
    if origin == action.to:
        return rejected(agent, "move", "already_there")
    return Draft(type="moved", agents=[agent], data={"from": origin, "to": action.to})


def _work(state: TownState, agent: str) -> Draft:
    me, rules = state.agents[agent], state.rules
    recipe = rules.recipes[me.job]
    if me.location != recipe.place:
        return rejected(agent, "work", "wrong_place")
    if me.energy < rules.work_energy:
        return rejected(agent, "work", "too_tired")
    if any(state.held(agent, item) < need for item, need in recipe.inputs.items()):
        return rejected(agent, "work", "missing_materials")

    has_tool = recipe.tool_bonus > 0 and state.held(agent, "tool") > 0
    quantity = recipe.quantity + (recipe.tool_bonus if has_tool else 0)
    origin = SOURCE
    if recipe.nature:
        origin = nature_account(recipe.nature)
        quantity = min(quantity, state.held(origin, recipe.output))
        if quantity == 0:
            return rejected(agent, "work", "nature_exhausted")

    transfers = [
        Transfer(origin=agent, target=SINK, resource=item, quantity=need)
        for item, need in recipe.inputs.items()
    ]
    transfers.append(
        Transfer(origin=origin, target=agent, resource=recipe.output, quantity=quantity)
    )
    wear = me.tool_wear + 1 if has_tool else me.tool_wear
    if wear >= rules.tool_uses:
        wear = 0
        transfers.append(Transfer(origin=agent, target=SINK, resource="tool", quantity=1))
    return Draft(
        type="worked",
        agents=[agent],
        transfers=transfers,
        energy={agent: -rules.work_energy},
        data={"job": me.job, "tool_wear": wear},
    )


def _change_job(state: TownState, agent: str, action: ChangeJob) -> Draft:
    me = state.agents[agent]
    if me.job == action.job:
        return rejected(agent, "change_job", "same_job")
    if me.location != state.rules.recipes[action.job].place:
        return rejected(agent, "change_job", "wrong_place")
    return Draft(type="job_changed", agents=[agent], data={"from": me.job, "job": action.job})


def _consume(state: TownState, agent: str, action: Consume) -> Draft:
    if state.held(agent, action.resource) < action.quantity:
        return rejected(agent, "consume", "not_enough_goods")
    gain = _energy_gain(state, agent, state.rules.nourishment[action.resource] * action.quantity)
    return Draft(
        type="consumed",
        agents=[agent],
        transfers=[
            Transfer(origin=agent, target=SINK, resource=action.resource, quantity=action.quantity)
        ],
        energy={agent: gain},
    )


def _give(state: TownState, agent: str, action: Give) -> Draft:
    if action.to == agent or action.to not in state.agents:
        return rejected(agent, "give", "unknown_person")
    if state.agents[action.to].location != state.agents[agent].location:
        return rejected(agent, "give", "person_not_here")
    if state.held(agent, action.resource) < action.quantity:
        return rejected(agent, "give", "not_enough_goods")
    return Draft(
        type="gave",
        agents=[agent, action.to],
        transfers=[
            Transfer(
                origin=agent,
                target=action.to,
                resource=action.resource,
                quantity=action.quantity,
            )
        ],
        trust=[_trust(state, action.to, agent, state.rules.trust_from_gift)],
    )


# --- Trading -------------------------------------------------------------------------------


def _trade(state: TownState, agent: str, action: Trade) -> list[Draft]:
    if state.agents[agent].location != "square":
        return [rejected(agent, "trade", "wrong_place")]
    if action.give == action.want:
        return [rejected(agent, "trade", "same_goods")]
    if state.held(agent, action.give) < action.give_quantity:
        return [rejected(agent, "trade", "not_enough_goods")]

    offer_id = f"o{state.offers_posted + 1}"
    mine = Offer(
        owner=agent,
        give=action.give,
        give_left=action.give_quantity,
        want=action.want,
        want_left=action.want_quantity,
        price=(action.give_quantity, action.want_quantity),
        day=state.day,
    )
    drafts = [
        Draft(
            type="offer_posted",
            agents=[agent],
            transfers=[
                Transfer(
                    origin=agent,
                    target=offer_account(offer_id),
                    resource=action.give,
                    quantity=action.give_quantity,
                )
            ],
            data={"offer": offer_id, **action.model_dump(exclude={"kind"})},
        )
    ]
    # Best price first, then oldest. Resting offers set the price, as at a market stall.
    candidates = sorted(
        (
            (offer.price[1] / offer.price[0], int(other_id[1:]), other_id, offer)
            for other_id, offer in state.offers.items()
            if offer.owner != agent and offer.give == mine.want and offer.want == mine.give
        ),
    )
    for _, _, other_id, resting in candidates:
        fill = _fill(resting, mine)
        if fill is None:
            continue
        received, paid = fill
        drafts.append(_settle(state, offer_id, mine, other_id, resting, received, paid))
        mine.give_left -= paid
        mine.want_left = max(0, mine.want_left - received)
        if resting.give_left == received or resting.want_left <= paid:
            drafts.append(
                close_offer(other_id, resting, resting.give_left - received, reason="filled")
            )
        if mine.give_left == 0 or mine.want_left == 0:
            drafts.append(close_offer(offer_id, mine, mine.give_left, reason="filled"))
            break
    return drafts


def _fill(resting: Offer, taker: Offer) -> tuple[int, int] | None:
    """Largest (received, paid) for the taker that both posted prices allow."""
    resting_give, resting_want = resting.price
    taker_give, taker_want = taker.price
    for received in range(min(resting.give_left, taker.want_left), 0, -1):
        paid = -(-received * resting_want // resting_give)  # rounded in favour of the stall
        if paid <= taker.give_left and paid * taker_want <= received * taker_give:
            return received, paid
    return None


def _settle(
    state: TownState,
    offer_id: str,
    mine: Offer,
    other_id: str,
    resting: Offer,
    received: int,
    paid: int,
) -> Draft:
    gain = state.rules.trust_from_trade
    return Draft(
        type="trade_settled",
        agents=[mine.owner, resting.owner],
        transfers=[
            Transfer(
                origin=offer_account(other_id),
                target=mine.owner,
                resource=resting.give,
                quantity=received,
            ),
            Transfer(
                origin=offer_account(offer_id),
                target=resting.owner,
                resource=mine.give,
                quantity=paid,
            ),
        ],
        trust=[
            _trust(state, mine.owner, resting.owner, gain),
            _trust(state, resting.owner, mine.owner, gain),
        ],
        data={"fills": {offer_id: [paid, received], other_id: [received, paid]}},
    )


def close_offer(offer_id: str, offer: Offer, refund: int, reason: str) -> Draft:
    transfers = []
    if refund:
        transfers.append(
            Transfer(
                origin=offer_account(offer_id),
                target=offer.owner,
                resource=offer.give,
                quantity=refund,
            )
        )
    return Draft(
        type="offer_closed",
        agents=[offer.owner],
        transfers=transfers,
        data={"offer": offer_id, "reason": reason},
    )


# --- Talking and believing -----------------------------------------------------------------


def find_partner(
    state: TownState, agent: str, action: Talk, phase: int, dice: random.Random
) -> str | Draft:
    """Who the character ends up talking to, or the refusal."""

    def busy(who: str) -> bool:
        return state.agents[who].last_talk == (state.day, phase)

    if action.to is not None and (action.to == agent or action.to not in state.agents):
        return rejected(agent, "talk", "unknown_person")
    here = [a for a in state.at(state.agents[agent].location) if a != agent]
    if action.to is not None and action.to not in here:
        return rejected(agent, "talk", "person_not_here")
    if not here:
        return rejected(agent, "talk", "nobody_here")
    if state.conversations_today >= state.rules.conversations_per_day:
        return rejected(agent, "talk", "no_more_conversations_today")
    free = [a for a in ([action.to] if action.to else here) if not busy(a)]
    if busy(agent) or not free:
        return rejected(agent, "talk", "already_in_conversation")
    return dice.choice(free)


def record_talk(
    state: TownState, agent: str, partner: str, lines: list[tuple[str, Utterance]]
) -> list[Draft]:
    """Record a finished conversation, keeping only claims the speaker really knew."""
    known = {who: set(state.agents[who].beliefs) for who in (agent, partner)}
    spoken = []
    beliefs = []
    for speaker, utterance in lines:
        listener = partner if speaker == agent else agent
        shares = [c for c in dict.fromkeys(utterance.shares) if c in known[speaker]]
        known[listener].update(shares)
        spoken.append({"speaker": speaker, "text": utterance.text, "shares": shares})
        beliefs += [(speaker, b) for b in utterance.beliefs if b.claim in known[speaker]]
    gain = state.rules.trust_from_talk
    talk = Draft(
        type="talked",
        agents=[agent, partner],
        trust=[_trust(state, agent, partner, gain), _trust(state, partner, agent, gain)],
        data={"lines": spoken},
    )
    return [talk, *(belief_changed(who, belief) for who, belief in beliefs)]


def belief_changed(agent: str, belief: BeliefUpdate) -> Draft:
    return Draft(
        type="belief_changed",
        agents=[agent],
        data={"claim": belief.claim, "confidence": belief.confidence},
    )


# --- The passing of time -------------------------------------------------------------------


def start_day(state: TownState) -> Draft:
    transfers = []
    for name, nature in sorted(state.rules.nature.items()):
        account = nature_account(name)
        growth = min(nature.regrowth, nature.capacity - state.held(account, nature.resource))
        if growth > 0:
            transfers.append(
                Transfer(origin=SOURCE, target=account, resource=nature.resource, quantity=growth)
            )
    return Draft(type="day_started", transfers=transfers)


def fall_night(state: TownState) -> list[Draft]:
    rules = state.rules
    transfers, energy, cold = [], {}, []
    for agent, me in sorted(state.agents.items()):
        loss = rules.night_energy
        if state.held(agent, "wood") > 0:
            transfers.append(Transfer(origin=agent, target=SINK, resource="wood", quantity=1))
        else:
            loss += rules.cold_energy
            cold.append(agent)
        energy[agent] = -min(loss, me.energy)
    drafts = [
        Draft(
            type="night_fell",
            agents=sorted(state.agents),
            transfers=transfers,
            energy=energy,
            data={"cold": cold},
        )
    ]
    for offer_id, offer in state.offers.items():
        if state.day - offer.day + 1 >= rules.offer_days:
            drafts.append(close_offer(offer_id, offer, offer.give_left, reason="expired"))
    return drafts
