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

You need [uv](https://docs.astral.sh/uv/). This part needs no account, API key or database.

```bash
uv sync
uv run som run scenarios/rumour.yaml --seed 7
uv run som show runs/<run> --day 6
```

`som run` prints a summary and keeps the run in a folder. `som show` checks the log against its
fingerprint and tells the story in Persian.

Add `--llm fake` to send every decision through the language-model path: prompt, strict parsing,
one retry, safe fallback. An offline stand-in answers in place of a real model.

## Use a real model for free

Cloudflare Workers AI gives every account 10,000 neurons a day at no charge. In the dashboard open
Workers AI, choose *Use REST API* and create a *Workers AI API Token*. Copy `.env.example` to
`.env`, fill in the account id and the token, then compare the models in
[models.yaml](models.yaml) on thirty fixed situations:

```bash
uv run --env-file .env som bench gemma-4-26b glm-4.7-flash gpt-oss-20b --first 1 --name trial
uv run --env-file .env som bench gemma-4-26b glm-4.7-flash gpt-oss-20b
```

The first command asks only two questions per model, to see that everything works. The second
writes `runs/bench/blind.md`, where the answers stand side by side without the models' names.

```bash
uv run --env-file .env som run scenarios/rumour.yaml --llm gemma-4-26b --days 3
uv run som replay runs/<run>
```

`som replay` repeats the run from its recorded answers, without network or cost. Spending stops
below 9,500 neurons a UTC day; `--limit` changes that and `som usage` shows the total. A run that
stops there continues the next day with `som resume runs/<run>`. On a paid Workers plan anything
above the free allowance is charged, so keep the limit.

## Store runs in PostgreSQL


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
| 3 | Real models on a free tier, daily budget, record and replay | built, not yet tried with a real model |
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
