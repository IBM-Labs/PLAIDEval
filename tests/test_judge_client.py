# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Judge client tests against a scripted fake endpoint (no network, no real server).

They pin the protocol-relevant behavior (JSON repair, the correction conversation, the
no-limit resend on context overflow, the reasoning-text fallback) and the transport behavior
(retries on transient failures, immediate failure on a rejected request, the concurrency cap).
"""

import asyncio
import json
from types import SimpleNamespace

import openai
import pytest

from plaideval.judge import (
    JudgeClient,
    JudgeConfig,
    JudgeContextOverflow,
    JudgeEmptyReply,
    JudgeInvalidJSON,
    JudgeTimeout,
    JudgeUnavailable,
    clean_json_text,
)
from plaideval.judge.client import JSON_CORRECTION_MESSAGE

# openai >= 3 ships its HTTP layer as httpx2; earlier versions use httpx.
try:
    import httpx2 as httpx
except ImportError:
    import httpx


def completion(content: str = "", reasoning: str = "") -> SimpleNamespace:
    """A minimal chat completion object, shaped like the SDK's."""
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def status_error(cls, status: int, message: str = "error"):
    """An SDK status error (e.g. ``openai.RateLimitError``) with a real HTTP response."""
    request = httpx.Request("POST", "http://judge.test/v1/chat/completions")
    return cls(message, response=httpx.Response(status, request=request), body=None)


class FakeEndpoint:
    """Replays a script of replies; each entry is a completion to return or an exception to raise.

    Records every request's keyword arguments, with messages copied at call time.
    """

    def __init__(self, script: list):
        self.script = list(script)
        self.calls = []
        self.in_flight = 0
        self.peak = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        """Serve the next scripted reply."""
        self.calls.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(0)
            step = self.script.pop(0)
            if isinstance(step, BaseException):
                raise step
            return step
        finally:
            self.in_flight -= 1

    async def close(self):
        """Nothing to release."""


def make_client(script: list, **config) -> tuple:
    """A client wired to a fake endpoint with the given script."""
    endpoint = FakeEndpoint(script)
    cfg = JudgeConfig(name="j", model="m", base_url="http://judge.test/v1", **config)
    return JudgeClient(cfg, api_key="k", openai_client=endpoint), endpoint


def run(client: JudgeClient, messages=None):
    """Send one request through ``client`` and return the response."""
    messages = messages or [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    return asyncio.run(client.complete_json(client.request(messages)))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Make backoff waits instant."""

    async def instant(_seconds):
        return None

    monkeypatch.setattr("plaideval.judge.client.asyncio.sleep", instant)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('Here you go: {"a": [1, 2,],} thanks', {"a": [1, 2]}),
        ("{'a': 'x'}", {"a": "x"}),
        ('{"a": "it\'s fine"}', {"a": "it's fine"}),
    ],
    ids=["plain", "fenced", "prose-and-trailing-commas", "single-quotes", "apostrophe-kept"],
)
def test_clean_json_text_repairs(raw, expected):
    """Common judge answer defects are repaired; valid JSON with apostrophes is left alone."""
    assert json.loads(clean_json_text(raw)) == expected


def test_request_carries_sampling_settings():
    """Every configured sampling field reaches the endpoint, under the configured token field."""
    client, endpoint = make_client(
        [completion('{"ok": true}')],
        temperature=0.0,
        max_tokens=123,
        seed=7,
        extra_body={"chat_template_kwargs": {"thinking": True}},
        token_limit_param="max_completion_tokens",
    )
    response = run(client)
    call = endpoint.calls[0]
    assert response.parsed == {"ok": True}
    assert call["model"] == "m" and call["temperature"] == 0.0 and call["seed"] == 7
    assert call["max_completion_tokens"] == 123 and "max_tokens" not in call
    assert call["extra_body"] == {"chat_template_kwargs": {"thinking": True}}


def test_unset_settings_are_not_sent():
    """``None`` means "send nothing", so the server's own default applies."""
    client, endpoint = make_client([completion("{}")], temperature=None, max_tokens=None, seed=None)
    run(client)
    assert not {"temperature", "max_tokens", "seed", "extra_body"} & set(endpoint.calls[0])


def test_invalid_json_gets_correction_rounds():
    """A non-JSON answer is followed by the fixed correction message, then parsed."""
    client, endpoint = make_client([completion("not json"), completion('{"v": 1}')])
    response = run(client)
    assert response.parsed == {"v": 1} and response.corrections == 1
    second = endpoint.calls[1]["messages"]
    assert second[-2] == {"role": "assistant", "content": "not json"}
    assert second[-1] == {"role": "user", "content": JSON_CORRECTION_MESSAGE}


def test_invalid_json_after_every_correction_raises():
    """Three unparseable answers (the first plus two corrections) raise JudgeInvalidJSON."""
    client, endpoint = make_client([completion("nope")] * 3)
    with pytest.raises(JudgeInvalidJSON):
        run(client)
    assert len(endpoint.calls) == 3


def test_context_overflow_resends_with_no_limit():
    """A budgeted request that overflows the window is resent once with no reply limit."""
    overflow = status_error(openai.BadRequestError, 400, "This model's maximum context length is")
    client, endpoint = make_client([overflow, completion("{}")], max_tokens=8000)
    response = run(client)
    assert response.unlimited_retry
    assert endpoint.calls[0]["max_tokens"] == 8000 and "max_tokens" not in endpoint.calls[1]


def test_context_overflow_with_no_limit_raises():
    """When the prompt alone overflows, the caller gets JudgeContextOverflow."""
    overflow = status_error(openai.BadRequestError, 400, "maximum context length exceeded")
    client, _ = make_client([overflow, overflow])
    with pytest.raises(JudgeContextOverflow):
        run(client)


def test_transient_failures_are_retried():
    """Rate limits and server errors are resent unchanged until an answer arrives."""
    client, endpoint = make_client(
        [
            status_error(openai.RateLimitError, 429),
            status_error(openai.InternalServerError, 503),
            completion('{"ok": 1}'),
        ]
    )
    assert run(client).parsed == {"ok": 1}
    assert endpoint.calls[0]["messages"] == endpoint.calls[2]["messages"]


def test_transient_failures_give_up():
    """After every transport retry fails, the caller gets JudgeUnavailable."""
    client, endpoint = make_client(
        [status_error(openai.RateLimitError, 429)] * 3, max_transport_retries=2
    )
    with pytest.raises(JudgeUnavailable):
        run(client)
    assert len(endpoint.calls) == 3


def test_rejected_request_fails_immediately():
    """A request the server rejects for a non-transient reason is not retried."""
    client, endpoint = make_client([status_error(openai.AuthenticationError, 401, "bad key")])
    with pytest.raises(JudgeUnavailable):
        run(client)
    assert len(endpoint.calls) == 1


def test_timeout_is_not_resent():
    """A timeout raises JudgeTimeout at once: at temperature 0 a resend would time out again."""
    request = httpx.Request("POST", "http://judge.test/v1/chat/completions")
    client, endpoint = make_client([openai.APITimeoutError(request=request)])
    with pytest.raises(JudgeTimeout) as caught:
        run(client)
    assert len(endpoint.calls) == 1
    assert [a.error for a in caught.value.attempts] == ["timeout"]


def test_empty_reply_on_every_retry_is_its_own_error():
    """Replies that stay empty are JudgeEmptyReply, not an outage."""
    client, endpoint = make_client([completion("")] * 3, max_transport_retries=2)
    with pytest.raises(JudgeEmptyReply) as caught:
        run(client)
    assert len(endpoint.calls) == 3
    assert [a.error for a in caught.value.attempts] == ["empty_reply"] * 3


def test_every_request_is_recorded():
    """Retries and correction rounds each add an attempt, with usage and latency."""
    reply = completion('{"ok": 1}')
    reply.usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=4)
    client, _ = make_client(
        [status_error(openai.RateLimitError, 429), completion("not json"), reply]
    )
    response = run(client)
    errors = [a.error for a in response.attempts]
    assert errors == ["RateLimitError", "invalid_json", None]
    assert [a.correction for a in response.attempts] == [0, 0, 1]
    assert response.attempts[-1].usage == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "reasoning_tokens": 4,
    }
    assert response.attempts[1].usage["reasoning_tokens"] is None
    assert all(isinstance(a.latency, float) for a in response.attempts)


def test_usage_missing_from_the_reply():
    """A reply with no usage block records every token count as None."""
    reply = completion('{"ok": 1}')
    reply.usage = None
    client, _ = make_client([reply])
    assert run(client).attempts[0].usage == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
    }


def test_empty_reply_falls_back_to_reasoning_then_retries():
    """Empty content uses the reasoning text; a reply with neither is retried."""
    client, _ = make_client([completion("", reasoning='thinking... {"r": 2}')])
    assert run(client).parsed == {"r": 2}
    client, endpoint = make_client([completion(""), completion('{"r": 3}')])
    assert run(client).parsed == {"r": 3} and len(endpoint.calls) == 2


def test_concurrency_is_capped():
    """No more than ``max_concurrent`` requests are in flight at once."""
    client, endpoint = make_client([completion("{}")] * 8, max_concurrent=2)

    async def many():
        req = client.request([{"role": "user", "content": "U"}])
        await asyncio.gather(*(client.complete_json(req) for _ in range(8)))

    asyncio.run(many())
    assert endpoint.peak <= 2


def test_canonical_request_is_stable():
    """Equal requests encode equally; any change to messages or settings changes the encoding."""
    client, _ = make_client([])
    a = client.request([{"role": "user", "content": "U"}])
    b = client.request([{"content": "U", "role": "user"}])
    assert a.canonical() == b.canonical()
    assert a.canonical() != a.with_max_tokens(None).canonical()
    assert a.canonical() != client.request([{"role": "user", "content": "V"}]).canonical()
