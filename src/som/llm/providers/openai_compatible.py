"""Any service with an OpenAI-style chat completions endpoint, such as Cloudflare Workers AI."""

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from som.llm.models import ModelSpec, fill_url, from_environment
from som.llm.types import ModelReply, ModelRequest, ModelUnavailable, QuotaExhausted

DAILY_ALLOWANCE_USED = 3036
"""Cloudflare's code for it. Being merely busy is a 429 as well, with another code."""
PAUSES = (2, 8, 30)
"""Seconds to wait before each new try after a passing problem."""


class OpenAICompatibleProvider:
    def __init__(
        self,
        spec: ModelSpec,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._spec = spec
        self._url = fill_url(spec.url)
        self._token = from_environment(spec.token_variable)
        self._client = client or httpx.Client(timeout=120)
        self._sleep = sleep

    def complete(self, request: ModelRequest) -> ModelReply:
        body = {
            "model": self._spec.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
            "max_completion_tokens": self._spec.max_output_tokens,
            **self._spec.options,
        }
        problem = ""
        for pause in (*PAUSES, None):
            try:
                response = self._client.post(
                    self._url, json=body, headers={"Authorization": f"Bearer {self._token}"}
                )
            except httpx.TransportError as error:
                problem = type(error).__name__
            else:
                if response.is_success:
                    return _read(response)
                problem = self._describe(response)
                if DAILY_ALLOWANCE_USED in _codes(response):
                    raise QuotaExhausted(f"the service says today's allowance is used: {problem}")
                if response.status_code not in {408, 429} and response.status_code < 500:
                    raise ModelUnavailable(f"{self._spec.model} refused the request: {problem}")
            if pause is not None:
                self._sleep(pause)
        raise ModelUnavailable(f"{self._spec.model} did not answer: {problem}")

    def _describe(self, response: httpx.Response) -> str:
        # Error bodies can quote the address, which holds the account id.
        text = response.text[:300].replace(self._url, "<url>").replace(self._token, "<token>")
        return f"HTTP {response.status_code} {text}"


def _codes(response: httpx.Response) -> set[int]:
    try:
        errors = response.json()["errors"]
        return {int(error["code"]) for error in errors}
    except (ValueError, KeyError, TypeError):
        return set()


def _read(response: httpx.Response) -> ModelReply:
    try:
        content: dict[str, Any] = response.json()
        answer = content["choices"][0]["message"].get("content")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise ModelUnavailable("the service sent something that is not a chat answer") from None
    if answer is None:  # everything went into reasoning
        answer = ""
    elif not isinstance(answer, str):  # JSON mode may hand over the object itself
        answer = json.dumps(answer, ensure_ascii=False)
    usage = content.get("usage") or {}
    return ModelReply(answer, usage.get("prompt_tokens"), usage.get("completion_tokens"))
