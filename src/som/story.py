"""Tells a log as a readable Persian story."""

from collections.abc import Iterator

from som.engine.events import Event
from som.experiments.runner import RunHeader

GOODS = {"food": "غذای خام", "wood": "هیزم", "tool": "ابزار", "meal": "خوراک پخته"}
PLACES = {"countryside": "دشت", "workshop": "کارگاه", "square": "میدان"}
JOBS = {
    "farmer": "کشاورزی",
    "woodcutter": "هیزم‌شکنی",
    "toolmaker": "ابزارسازی",
    "cook": "آشپزی",
}


def tell(header: RunHeader, events: list[Event], day: int | None = None) -> Iterator[str]:
    names = {p.id: p.name.fa for p in header.personas}
    for event in events:
        if day is not None and event.day != day:
            continue
        if event.type == "day_started":
            yield f"\n— روز {event.day} —"
        elif line := _line(event, names):
            yield line


def _line(event: Event, names: dict[str, str]) -> str | None:
    who = names[event.agents[0]] if event.agents else ""
    moved = "، ".join(f"{t.quantity} {GOODS[t.resource]}" for t in event.transfers)
    match event.type:
        case "claim_introduced":
            return f"{who} خبری شنید: «{event.data['text']}»"
        case "moved":
            return f"{who} به {PLACES[event.data['to']]} رفت."
        case "worked":
            made = event.transfers
            gained = [t for t in made if t.target == event.agents[0]]
            goods = "، ".join(f"{t.quantity} {GOODS[t.resource]}" for t in gained)
            return f"{who} کار کرد و {goods} به دست آورد."
        case "job_changed":
            return f"{who} سراغ {JOBS[event.data['job']]} رفت."
        case "consumed":
            return f"{who} {moved} خورد."
        case "trade_settled":
            first, second = event.transfers
            return (
                f"{who} از {names[event.agents[1]]} {first.quantity} {GOODS[first.resource]}"
                f" گرفت و {second.quantity} {GOODS[second.resource]} داد."
            )
        case "gave":
            return f"{who} به {names[event.agents[1]]} {moved} بخشید."
        case "talked":
            return "\n".join(f"  {names[x['speaker']]}: {x['text']}" for x in event.data["lines"])
        case "night_fell" if event.data["cold"]:
            return f"شب، {'، '.join(names[a] for a in event.data['cold'])} بی‌هیزم ماند."
        case _:
            return None
