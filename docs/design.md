# Design

## The loop

```
scenario ─► engine (pure rules) ─► event log ─► JSONL file, PostgreSQL
              ▲ proposals   │ what this character may know
              │             ▼
            policy: rules, or a language model
```

A day has six phases. In the morning every character sees the town and plans the whole day at
once. No one sees another's plan. In each phase the engine takes the characters in an order drawn
from the seed and accepts or refuses each proposal. People who leave do so at the end of a phase.
At night everyone burns one unit of firewood and loses energy.

Planning a day at a time is a cost decision: one model call per character per day, plus a capped
number of conversations. The price is that a character cannot react to what happens at noon until
the next morning.

## The event log

`apply` in `engine/state.py` is the only function that changes the town, and it takes one event.
`rules.py` reads the state and returns events. That gives three things:

- The state after any event can be rebuilt from the log (`rebuild` in `experiments/runner.py`).
- A run has a fingerprint: SHA-256 over the header and every event. Wall-clock time and run ids
  are not part of it.
- `agents` on each event says who took part, which is what long-term memory will be built from.

Randomness never comes from a shared generator. Each decision derives its own from the seed and
its place in the run (`engine/clock.py`), so a run can later be forked or resumed at any day.

## Goods

Every change of goods is a transfer between two accounts, as in double-entry bookkeeping. New
goods come from `source` and used-up goods go to `sink`, so all accounts always sum to zero.
Only regrowth, starting goods and crafting that used up materials may draw on `source`.
`tests/test_conservation.py` checks this against random behaviour.

Trading works like a market stall. Goods on offer leave the owner's hands, matching offers trade
at the price of the one posted first, and what is unsold returns after two days.

## Knowledge

`agents/observation.py` is the only way information reaches a mind. It leaves out other people's
goods, energy and beliefs. Whether a claim is true exists only in the scenario, for measurement.
A character can pass on, or change its mind about, only news it has heard.

## Language models

A model's answer is untrusted text. It must match the schema exactly. A malformed answer is asked
for once more with the reason, and then replaced by a safe default. The log records how often each
happened. The fake provider reads the very prompt a real model would get, and a test checks that it
leads to the same town as the rules do. This shows that the prompt holds enough to act on.

## Cost and repetition

```
LanguageModelPolicy ─► Cassette ─► Budgeted ─► provider
```

- **Cassette** keeps every answer, filed under a hash of the model, its settings and the exact
  prompt. A service's `seed` is only a best effort, so this is what makes a run repeatable.
  Resuming is the same thing: the run starts again from day one, takes the recorded answers, and
  asks the model only for the rest. If a prompt no longer matches the recording, it stops with an
  error and never mixes old and new answers.
- **Budgeted** works out the most a call could cost before making it, and refuses if that could
  pass the day's limit. A token is at least one byte, so the estimate errs on the high side. The
  total is kept per machine; Cloudflare's own count stays the final word.
- **One run, one model.** When the allowance ends, the run waits. Switching to another model half
  way would leave a result that belongs to neither.

Repetition has three meanings here. The engine is deterministic for a seed. A recorded run replays
exactly. Asking a real model again gives a different run, which is why experiments need several.

## Choosing a model

`som bench` puts the same thirty situations to each model: valid answers, actions the rules allow,
news it was asked to judge and did, pure Persian script, and cost. Natural Persian and staying in
character are left to people, on a sheet that hides the names.

## Known limits

- Rule-based characters pass news on and judge it, but believing it does not change how they work
  or trade. As a baseline they cover the spread of a rumour, not its economic effect.
- The cap on conversations per day exists to save calls. It also shapes how fast news can travel,
  so it must be equal in every arm of an experiment.
- Trust changes by fixed amounts after trades, gifts and conversations. Nothing lowers it yet.
