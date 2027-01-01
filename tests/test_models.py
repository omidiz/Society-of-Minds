"""Real models, without one: a stand-in web service answers the requests."""

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from helpers import ROOT, town_header
from som.experiments.runner import RunHeader
from som.experiments.session import live_through, replay
from som.llm.budget import Budgeted, Ledger
from som.llm.cassette import Cassette, read_calls
from som.llm.models import ModelSpec, load_models
from som.llm.providers.fake import FakeProvider
from som.llm.providers.openai_compatible import OpenAICompatibleProvider
from som.llm.types import (
    ModelReply,
    ModelRequest,
    ModelUnavailable,
    Provider,
    QuotaExhausted,
    ReplayMismatch,
)
from som.storage.jsonl import RunFolder

ACCOUNT, TOKEN = "account-0123", "token-4567"
QUESTION = ModelRequest("system", "question", "speak")
SPEC = ModelSpec(
    url="https://models.test/{CLOUDFLARE_ACCOUNT_ID}/chat",
    model="small",
    token_variable="CLOUDFLARE_API_TOKEN",
    neurons_per_million_input=10_000,
    neurons_per_million_output=30_000,
    max_output_tokens=1_000,
    options={"temperature": 0.5},
)


@pytest.fixture(autouse=True)
def _secrets(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", ACCOUNT)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", TOKEN)
    monkeypatch.delenv("SOM_DATABASE_URL", raising=False)


def answer(text: str | None = "سلام", usage: dict | None = None) -> httpx.Response:
    usage = {"prompt_tokens": 100, "completion_tokens": 10} if usage is None else usage
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}], "usage": usage})


def refusal(status: int, code: int) -> httpx.Response:
    return httpx.Response(status, json={"errors": [{"code": code, "message": ACCOUNT + TOKEN}]})


def service(*responses: httpx.Response | Exception):
    """A provider whose service gives these responses in order, plus what it was sent."""
    queue, requests, pauses = list(responses), [], []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    client = httpx.Client(transport=httpx.MockTransport(handle))
    return OpenAICompatibleProvider(SPEC, client, pauses.append), requests, pauses


def test_a_question_is_sent_and_its_cost_is_read():
    provider, requests, _ = service(answer())
    assert provider.complete(QUESTION) == ModelReply("سلام", 100, 10)
    sent = json.loads(requests[0].content)
    assert requests[0].url == f"https://models.test/{ACCOUNT}/chat"
    assert requests[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert sent["model"] == "small"
    assert sent["max_completion_tokens"] == 1_000
    assert sent["temperature"] == 0.5
    assert [m["content"] for m in sent["messages"]] == ["system", "question"]


def test_an_answer_lost_to_reasoning_counts_as_empty():
    provider, *_ = service(answer(None))
    assert provider.complete(QUESTION).text == ""


def test_passing_problems_are_tried_again():
    provider, requests, pauses = service(
        refusal(429, 3040), httpx.ReadTimeout("slow"), httpx.Response(502), answer()
    )
    assert provider.complete(QUESTION).text == "سلام"
    assert len(requests) == 4
    assert pauses == sorted(pauses) and len(pauses) == 3


def test_a_lasting_problem_stops_the_run():
    provider, requests, _ = service(*[refusal(429, 3040)] * 4)
    with pytest.raises(ModelUnavailable, match="did not answer"):
        provider.complete(QUESTION)
    assert len(requests) == 4


def test_a_used_up_allowance_or_a_bad_key_is_not_tried_again():
    provider, requests, _ = service(refusal(429, 3036))
    with pytest.raises(QuotaExhausted):
        provider.complete(QUESTION)
    assert len(requests) == 1

    provider, requests, _ = service(refusal(401, 10000))
    with pytest.raises(ModelUnavailable) as stop:
        provider.complete(QUESTION)
    assert len(requests) == 1
    assert TOKEN not in str(stop.value)


def test_a_missing_key_is_named(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN")
    with pytest.raises(ValueError, match="CLOUDFLARE_API_TOKEN"):
        OpenAICompatibleProvider(SPEC)


def test_shipped_models_load_and_hold_no_account():
    path = ROOT / "models.yaml"
    for spec in load_models(path).values():
        assert "{CLOUDFLARE_ACCOUNT_ID}" in spec.url


# --- Budget ---------------------------------------------------------------------------------


class Costing:
    """Answers with the worst usage possible."""

    def __init__(self, known: bool = True) -> None:
        self.calls = 0
        self._known = known

    def complete(self, request: ModelRequest) -> ModelReply:
        self.calls += 1
        size = len((request.system + request.prompt).encode())
        return ModelReply("-", size, SPEC.max_output_tokens) if self._known else ModelReply("-")


@pytest.mark.parametrize("known", [True, False])
def test_the_day_never_goes_over_its_limit_and_then_starts_afresh(tmp_path, known):
    day = [date(2027, 1, 1)]
    ledger = Ledger(tmp_path / "usage.jsonl", lambda: day[0])
    inner = Costing(known)
    budget = Budgeted(inner, SPEC, ledger, limit=100)
    with pytest.raises(QuotaExhausted):
        for _ in range(10):
            budget.complete(QUESTION)
    assert inner.calls == 3
    assert 90 <= ledger.spent_today() <= 100

    another_run = Budgeted(inner, SPEC, Ledger(tmp_path / "usage.jsonl", lambda: day[0]), 100)
    with pytest.raises(QuotaExhausted):
        another_run.complete(QUESTION)
    day[0] = date(2027, 1, 2)
    assert another_run.complete(QUESTION)


# --- Recording ------------------------------------------------------------------------------


class Stopping:
    """Runs out after a number of calls."""

    def __init__(self, inner: Provider, calls: int) -> None:
        self._inner = inner
        self.left = calls

    def complete(self, request: ModelRequest) -> ModelReply:
        if self.left == 0:
            raise QuotaExhausted("enough for today")
        self.left -= 1
        return self._inner.complete(request)


class Silent:
    def complete(self, request: ModelRequest) -> ModelReply:
        raise AssertionError("the model was asked")


def started(path: Path, days: int = 6) -> RunFolder:
    header = RunHeader(**(town_header("rumour", days=days).model_dump() | {"mind": "small"}))
    folder = RunFolder(path)
    folder.create(header.model_copy(update={"model": SPEC}))
    return folder


def test_a_finished_run_replays_without_the_model(tmp_path):
    folder = started(tmp_path / "run")
    live_through(folder, FakeProvider(7))
    recorded = folder.calls.read_bytes()
    replay(folder)
    assert folder.calls.read_bytes() == recorded


def test_a_stopped_run_continues_to_the_same_end(tmp_path):
    whole, parts = started(tmp_path / "whole"), started(tmp_path / "parts")
    live_through(whole, FakeProvider(7))

    with pytest.raises(QuotaExhausted):
        live_through(parts, Stopping(FakeProvider(7), 40))
    assert not parts.is_finished()
    assert len(read_calls(parts.calls)) == 40
    with parts.calls.open("a", encoding="utf-8") as file:
        file.write('{"key": "half a li')  # as if the machine went down

    remaining = len(read_calls(whole.calls)) - 40
    provider = Stopping(FakeProvider(7), remaining)
    live_through(parts, provider)
    assert provider.left == 0
    assert parts.read() == whole.read()


def test_changed_prompts_are_noticed_instead_of_mixed_in(tmp_path, monkeypatch):
    folder = started(tmp_path / "run", days=2)
    live_through(folder, FakeProvider(7))
    monkeypatch.setattr("som.agents.llm_policy._template", lambda name: "another prompt")
    with pytest.raises(ReplayMismatch):
        replay(folder)
    with pytest.raises(ReplayMismatch):
        live_through(folder, Silent())


def test_an_answer_belongs_to_one_model(tmp_path):
    path = tmp_path / "calls.jsonl"
    Cassette(path, "one", Costing()).complete(QUESTION)
    assert Cassette(path, "one", None).complete(QUESTION).text == "-"
    with pytest.raises(ReplayMismatch):
        Cassette(path, "other", None).complete(QUESTION)


def test_no_secret_reaches_the_run_folder(tmp_path):
    folder = started(tmp_path / "run", days=1)
    fake = FakeProvider(7)

    def handle(request: httpx.Request) -> httpx.Response:
        system, user = (m["content"] for m in json.loads(request.content)["messages"])
        task = "speak" if "<conversation>" in user else "plan"
        return answer(fake.complete(ModelRequest(system, user, task)).text)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    provider = OpenAICompatibleProvider(SPEC, client)
    ledger = Ledger(tmp_path / "usage.jsonl")
    live_through(folder, Budgeted(provider, SPEC, ledger, limit=1_000_000))
    assert ledger.spent_today() > 0
    for file in tmp_path.rglob("*.json*"):
        content = file.read_text(encoding="utf-8")
        assert ACCOUNT not in content and TOKEN not in content
