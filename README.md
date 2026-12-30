# Society of Minds

[![CI](https://github.com/omidiz/Society-of-Minds/actions/workflows/ci.yml/badge.svg)](https://github.com/omidiz/Society-of-Minds/actions/workflows/ci.yml)

A small virtual town whose eight Persian-speaking characters each have their own goals, knowledge
and temperament. Put something into the town, such as a false rumour, and see what changes.

The point is less the town than what makes it trustworthy as an experiment:

- **The same run, every time.** The town changes only through an event log. The same seed gives
  the same log, checked by a fingerprint, and any state can be rebuilt from the log.
- **Minds propose, the town decides.** A character can ask for anything. Fixed rules decide what
  happens, so nobody can spend goods they do not have.
- **No leaked answers.** A character sees only its own goods, beliefs and experiences. Nothing
  tells it that a piece of news is false.
- **A baseline to beat.** Plain rule-based characters live under the same laws, so any claim
  about language models can be compared with characters that use none.

> Results describe artificial agents under artificial rules. They must not be generalised to
> human societies.

## Try it

You need [uv](https://docs.astral.sh/uv/). No account, API key or database is needed.

```bash
uv sync
uv run som run scenarios/rumour.yaml --seed 7
uv run som show runs/<file>.jsonl --day 6
```

`som run` prints a summary and writes the log. `som show` checks the log against its
fingerprint and tells the story in Persian.

Add `--llm fake` to send every decision through the language-model path: prompt, strict parsing,
one retry, safe fallback. An offline stand-in answers in place of a real model.

To store runs in PostgreSQL as well:

```bash
docker compose up -d --wait
export SOM_DATABASE_URL=postgresql://som:som@localhost:5432/som
```

## Status

| Stage | | |
|---|---|---|
| 0 | Project skeleton and CI | done |
| 1 | Town engine and event log | done |
| 2 | Rule-based characters, offline model stand-in, `som run` | done |
| 3 | Real models on free tiers, daily budget, record and replay | next |
| 4 | Model-driven characters with LangGraph | |
| 5 | Long-term memory, reflection, persona consistency | |
| 6 | Forking a run, and the rumour experiment | |
| 7 | Bilingual web viewer for recorded runs | |
| 8 | Newcomers, shortage, new laws, money, limited communication, groups | |

How it works and why: [docs/design.md](docs/design.md).

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The PostgreSQL test runs only when `SOM_TEST_DATABASE_URL` is set. CI always runs it.
