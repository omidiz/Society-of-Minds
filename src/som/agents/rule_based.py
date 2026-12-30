"""Characters driven by plain rules.

They are the baseline any language model has to beat, and they cost nothing to run.
"""

import math

from som.agents.observation import Conversation, KnownClaim, Observation
from som.agents.policy import Decision
from som.engine.actions import (
    Action,
    BeliefUpdate,
    ChangeJob,
    Consume,
    DayPlan,
    Give,
    Move,
    Resource,
    Rest,
    Talk,
    Trade,
    Utterance,
    Work,
)
from som.engine.clock import rng

VALUE: dict[Resource, int] = {"food": 1, "wood": 1, "meal": 2, "tool": 4}
EDIBLE: tuple[Resource, Resource] = ("meal", "food")
HUNGRY = 80
FULL = 95
BELIEVED = 50


class RuleBasedPolicy:
    def __init__(self, seed: int) -> None:
        self._seed = seed

    def plan_day(self, seen: Observation) -> Decision[DayPlan]:
        return Decision(_Planner(seen, self._seed).plan())

    def speak(self, seen: Observation, conversation: Conversation) -> Decision[Utterance]:
        dice = rng(self._seed, "speak", seen.me.id, seen.day, seen.phase, len(conversation.lines))
        beliefs = _judge(seen)
        confidence = {c.id: c.my_confidence for c in seen.claims if c.my_confidence is not None}
        confidence |= {b.claim: b.confidence for b in beliefs}
        said = {claim for line in conversation.lines for claim in line.shares}
        partner = conversation.partner
        news = [
            c
            for c in seen.claims
            if c.id not in said
            and c.heard_from != partner.id
            and confidence[c.id] >= BELIEVED
            and dice.randrange(100) < seen.me.traits.sociability
        ]
        if news:
            text = f"{partner.name}، شنیده‌ام که {news[0].text}"
            return Decision(Utterance(text=text, shares=[news[0].id], beliefs=beliefs))
        if beliefs:
            believed = beliefs[0].confidence >= BELIEVED
            text = "که این‌طور! باید حواسم باشد." if believed else "راستش باورش برایم سخت است."
        elif not conversation.lines:
            text = f"سلام {partner.name}، حالت چطور است؟"
        else:
            text = dice.choice(["روزگار می‌گذرد.", "خدا را شکر، کار هست.", "فعلاً که سرم شلوغ است."])
        return Decision(Utterance(text=text, beliefs=beliefs))


def _judge(seen: Observation) -> list[BeliefUpdate]:
    """Make up one's mind about news not judged yet: trust the teller, minus one's doubt."""

    def confidence(claim: KnownClaim) -> int:
        trust = 100 if claim.heard_from is None else seen.trust[claim.heard_from]
        return max(0, min(100, trust + 30 - seen.me.traits.skepticism // 2))

    return [
        BeliefUpdate(claim=c.id, confidence=confidence(c))
        for c in seen.claims
        if c.my_confidence is None
    ]


class _Planner:
    """Plans one day by keeping a rough forecast of where the character will be."""

    def __init__(self, seen: Observation, seed: int) -> None:
        self.seen = seen
        self.rules = seen.rules
        self.dice = rng(seed, "plan", seen.me.id, seen.day)
        self.actions: list[Action] = []
        self.goods: dict[Resource, int] = {r: seen.goods.get(r, 0) for r in VALUE}
        self.location = seen.location
        self.energy = seen.energy
        self.job = seen.job

    def plan(self) -> DayPlan:
        self._eat()
        reason = self._reconsider_job()
        workplace = self.rules.recipes[self.job].place
        self._help_someone()
        if self.location == "square":
            self._visit_market()
            self._go(workplace)
            while self._free() and self._can_work():
                self._work()
        else:
            self._go(workplace)
            # Leave room for the walk to the square, one trade and one more errand there.
            while self._free() > 3 and self._can_work():
                self._work()
            self._go("square")
            self._visit_market()
        self.actions += [Rest()] * self._free()
        return DayPlan(reason=reason, actions=self.actions, beliefs=_judge(self.seen))

    def _free(self) -> int:
        return self.rules.phases_per_day - len(self.actions)

    def _go(self, place: str) -> None:
        if self.location != place and self._free():
            self.actions.append(Move(to=place))
            self.location = place

    def _eat(self) -> None:
        if self.energy >= HUNGRY:
            return
        for dish in EDIBLE:
            if self.goods[dish] and self._free():
                worth = self.rules.nourishment[dish]
                amount = min(self.goods[dish], math.ceil((FULL - self.energy) / worth))
                self.actions.append(Consume(resource=dish, quantity=amount))
                self.goods[dish] -= amount
                self.energy = min(self.rules.max_energy, self.energy + amount * worth)
                return

    def _edible(self) -> int:
        return sum(self.goods[dish] for dish in EDIBLE)

    def _reconsider_job(self) -> str:
        """Farm when destitute, and return to one's own trade once the larder is full."""
        own = self.seen.me.job
        wanted = self.job
        reason = "کار هر روزم را ادامه می‌دهم."
        if self.job != "farmer" and not self._edible() and not self._has_livelihood():
            wanted, reason = "farmer", "دستم خالی است؛ باید خودم غذا به دست بیاورم."
        elif self.job != own and self._edible() >= 6:
            wanted, reason = own, "حالا که غذا دارم، به کار خودم برمی‌گردم."
        if wanted != self.job:
            self._go(self.rules.recipes[wanted].place)
            self.actions.append(ChangeJob(job=wanted))
            self.job = wanted
        return reason

    def _has_livelihood(self) -> bool:
        """Something to sell, or the materials to make it."""
        recipe = self.rules.recipes[self.job]
        ready = all(self.goods[item] >= need for item, need in recipe.inputs.items())
        return ready or self.goods[recipe.output] > 0

    def _can_work(self) -> bool:
        recipe = self.rules.recipes[self.job]
        enough = 10 + self.seen.me.traits.ambition // 10
        return (
            self.location == recipe.place
            and self.goods[recipe.output] < enough
            and self.energy >= self.rules.work_energy
            and all(self.goods[item] >= need for item, need in recipe.inputs.items())
        )

    def _work(self) -> None:
        recipe = self.rules.recipes[self.job]
        self.actions.append(Work())
        self.energy -= self.rules.work_energy
        for item, need in recipe.inputs.items():
            self.goods[item] -= need
        self.goods[recipe.output] += recipe.quantity

    def _help_someone(self) -> None:
        if self.seen.me.traits.generosity < 60 or self._edible() < 6:
            return
        for person in self.seen.people_here:
            if person.looks_exhausted and self._free():
                dish: Resource = "food" if self.goods["food"] >= 2 else "meal"
                amount = min(2, self.goods[dish])
                self.actions.append(Give(to=person.id, resource=dish, quantity=amount))
                self.goods[dish] -= amount
                return

    def _visit_market(self) -> None:
        for offer in self._offers():
            if self._free():
                self.actions.append(offer)
        if self._free() and self.dice.randrange(100) < self.seen.me.traits.sociability:
            self.actions.append(Talk())

    def _offers(self) -> list[Trade]:
        """Swap what one has too much of for what one lacks most."""
        # An empty larder comes before a cold night.
        essentials: list[Resource] = ["wood", "food"] if self._edible() else ["food", "wood"]
        targets = dict.fromkeys(essentials, 4)
        for item, need in self.rules.recipes[self.job].inputs.items():
            targets[item] = targets.get(item, 0) + 2 * need
        if self.rules.recipes[self.job].tool_bonus:
            targets["tool"] = 1
        if self.job != "cook":
            targets["meal"] = 2
        # Ties keep the order above: essentials, then materials, then comforts.
        shortages = sorted(
            ((self.goods[item] / target, item, target) for item, target in targets.items()),
            key=lambda shortage: shortage[0],
        )
        offers = []
        for ratio, item, target in shortages:
            spare = {
                r: self.goods[r] - targets.get(r, 2 if r == "meal" else 0)
                for r in VALUE
                if r != item
            }
            surplus = max(spare, key=lambda r: spare[r] * VALUE[r])
            budget = max(0, spare[surplus]) * VALUE[surplus]
            wanted = min(target - self.goods[item], budget // VALUE[item])
            if ratio >= 1 or wanted < 1:
                continue
            price = math.ceil(wanted * VALUE[item] / VALUE[surplus])
            offers.append(Trade(give=surplus, give_quantity=price, want=item, want_quantity=wanted))
            self.goods[surplus] -= price
        return offers
