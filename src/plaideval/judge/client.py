# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""An async client for one judge served behind an OpenAI-compatible chat completions endpoint.

This is transport only. It sends one :class:`JudgeRequest` and returns one parsed
:class:`JudgeResponse`; it knows nothing about prompts, verifiers, batching, votes or caching.
Anything that serves the chat completions API works: vLLM, OpenAI, Azure OpenAI, Together, Ollama
or a LiteLLM proxy (which also reaches Anthropic, Bedrock and Vertex).

Two kinds of retry, kept separate on purpose:

* **Transport retries** (rate limits, connection errors, 5xx, empty replies) resend the same
  messages with exponential backoff. They cannot change what the judge is asked. A timeout is not
  resent.
* **JSON corrections** change the conversation: when an answer does not parse, the answer and a
  fixed correction message are appended and the judge is asked again, up to
  :data:`JSON_CORRECTIONS` times. This is part of the judging protocol, so its wording and count
  are fixed.

Unrecoverable outcomes raise a :class:`JudgeError` subclass instead of returning a verdict-shaped
value, so the caller decides what each one means for scoring. Every HTTP request is recorded as an
:class:`Attempt` (latency, token usage, error), on the response and on the error alike, so the
caller can log every request a call made.
"""

import asyncio
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import openai

logger = logging.getLogger(__name__)

#: Message appended after an answer that is not valid JSON. Part of the judging protocol.
JSON_CORRECTION_MESSAGE = (
    "Your response was not valid JSON. Return ONLY a valid JSON object, no prose or markdown "
    "fences."
)
#: Correction rounds after the first answer (so at most three answers per request).
JSON_CORRECTIONS = 2

# Wording servers use when a prompt does not fit the context window. Matched on the message,
# because the error reaches us as a generic 400 whose text comes from the server (vLLM and hosted
# endpoints use these phrases).
_CONTEXT_OVERFLOW_MARKERS = (
    "exceeds model's maximum context",
    "maximum context length",
    "context_length_exceeded",
    "reduce the length of the messages",
    # vLLM, when a request with no reply limit has a prompt that fills the whole window.
    "max_tokens must be at least 1",
)


@dataclass(frozen=True)
class Attempt:
    """One HTTP request made while answering a :class:`JudgeRequest`.

    A request can take several: transport retries, JSON correction rounds and the no-limit resend
    after a context overflow each send one more.

    Attributes:
        latency: Wall time of the request in seconds, rounded to 3 decimals (time spent waiting
            for a free concurrency slot is not counted).
        usage: ``{"prompt_tokens", "completion_tokens", "reasoning_tokens"}`` as the server
            reported them; a count the server did not report is ``None``, never estimated.
        error: Why this request gave no usable answer (``"timeout"``, ``"empty_reply"``,
            ``"invalid_json"``, ``"context_overflow"``, or the error class for other failures),
            or ``None``.
        correction: JSON correction round this request belongs to (0 for the first answer).
        no_reply_limit: True when sent with no reply limit after a context overflow.
    """

    latency: float
    usage: dict
    error: Optional[str] = None
    correction: int = 0
    no_reply_limit: bool = False


class JudgeError(RuntimeError):
    """A judge request that produced no usable answer.

    Attributes:
        attempts: Every HTTP request the call made before failing (:class:`Attempt`); empty
            until the client fills it in.
    """

    attempts: tuple = ()


class JudgeContextOverflow(JudgeError):
    """The prompt does not fit the judge's context window, even with no reply limit.

    A retry cannot fix this; a shorter prompt (fewer criteria per call) can.
    """


class JudgeInvalidJSON(JudgeError):
    """Every answer, including those after the correction rounds, failed to parse as JSON."""


class JudgeTimeout(JudgeError):
    """A request got no answer within ``timeout``."""


class JudgeEmptyReply(JudgeError):
    """Every transport retry returned neither content nor reasoning text."""


class JudgeUnavailable(JudgeError):
    """The endpoint kept failing (rate limits, connection or server errors) after every transport
    retry, or rejected the request outright. Unlike the other errors this one means the judge is
    down, not that one request failed, so scoring stops instead of recording no verdict."""


@dataclass(frozen=True)
class JudgeConfig:
    """How to reach one judge and how to sample from it.

    Attributes:
        name: Short judge name used in output paths and reports, e.g. ``"gpt-oss-120b"``.
        model: Model id the endpoint serves.
        base_url: Endpoint base URL, e.g. ``"http://localhost:8000/v1"``.
        api_key_env: Name of the environment variable holding the API key. The key itself is
            never stored in a config. Unset or empty sends a placeholder, which local servers
            accept.
        temperature: Sampling temperature; ``None`` sends none (the server's default).
        max_tokens: Reply token budget; ``None`` sends no limit.
        seed: Sampling seed; ``None`` sends none.
        extra_body: Extra request fields passed through as-is, e.g.
            ``{"chat_template_kwargs": {"thinking": True}}`` or ``{"reasoning_effort": "high"}``.
        token_limit_param: Request field that carries ``max_tokens``. Some hosted reasoning models
            accept only ``"max_completion_tokens"``.
        max_concurrent: Requests in flight at once, across all callers of this client.
        timeout: Seconds per request. A request that exceeds it is not resent.
        max_transport_retries: Retries per answer for transport failures.
    """

    name: str
    model: str
    base_url: str
    api_key_env: str = "OPENAI_API_KEY"
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 8000
    seed: Optional[int] = 0
    extra_body: dict = field(default_factory=dict)
    token_limit_param: str = "max_tokens"
    max_concurrent: int = 16
    timeout: float = 600.0
    max_transport_retries: int = 6


@dataclass(frozen=True)
class JudgeRequest:
    """One judge call: the messages plus the sampling settings that determine the answer.

    Everything that can change the answer is in this object and nothing else is, so it is the
    natural key for any cache layered above the client (see :meth:`canonical`).

    Attributes:
        model: Model id.
        messages: Chat messages, ``({"role": ..., "content": ...}, ...)``.
        temperature: Sampling temperature, or ``None``.
        max_tokens: Reply budget, or ``None`` for no limit.
        seed: Sampling seed, or ``None``.
        extra_body: Extra request fields.
        token_limit_param: Request field carrying ``max_tokens``.
    """

    model: str
    messages: tuple
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 8000
    seed: Optional[int] = 0
    extra_body: dict = field(default_factory=dict)
    token_limit_param: str = "max_tokens"

    def canonical(self) -> str:
        """A canonical JSON encoding of the request (sorted keys, no whitespace).

        Returns:
            A string that is equal for two requests exactly when they ask the same thing.
        """
        return json.dumps(
            {
                "model": self.model,
                "messages": [dict(m) for m in self.messages],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "seed": self.seed,
                "extra_body": self.extra_body,
                "token_limit_param": self.token_limit_param,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    def with_max_tokens(self, max_tokens: Optional[int]) -> "JudgeRequest":
        """A copy of this request with a different reply budget.

        Args:
            max_tokens: New budget, or ``None`` for no limit.

        Returns:
            The new request.
        """
        return JudgeRequest(
            model=self.model,
            messages=self.messages,
            temperature=self.temperature,
            max_tokens=max_tokens,
            seed=self.seed,
            extra_body=self.extra_body,
            token_limit_param=self.token_limit_param,
        )


@dataclass(frozen=True)
class JudgeResponse:
    """The parsed answer to one :class:`JudgeRequest`.

    Attributes:
        parsed: The answer's JSON object.
        raw_text: The final answer's text, before JSON cleanup.
        corrections: JSON correction rounds it took (0 when the first answer parsed).
        unlimited_retry: True when the request was resent with no reply limit because the
            budgeted one overflowed the context window.
        attempts: Every HTTP request it took (:class:`Attempt`), in order; the last one gave the
            answer.
    """

    parsed: Any
    raw_text: str
    corrections: int
    unlimited_retry: bool
    attempts: tuple = ()


def is_context_overflow(exc: BaseException) -> bool:
    """Whether an error is the server rejecting a prompt as too long for its window.

    Args:
        exc: Any exception raised by a request.

    Returns:
        True when the error message carries a known context-overflow phrase.
    """
    text = str(exc).lower()
    return any(marker in text for marker in _CONTEXT_OVERFLOW_MARKERS)


def clean_json_text(raw_text: str) -> str:
    """Best-effort repair of a judge answer into parseable JSON.

    In order: strip a markdown fence; cut to the outermost ``{...}``; drop trailing commas; and
    only if the text still does not parse, convert single-quoted keys and values to double
    quotes. The repair is part of the judging protocol (it decides which answers parse), so
    widen or narrow it only with a reason.

    Args:
        raw_text: The answer text.

    Returns:
        The repaired text, which may still fail to parse.
    """
    text = raw_text.strip()
    if not text:
        return text
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    if not text.startswith("{"):
        start = text.find("{")
        if start != -1:
            text = text[start:]
    if not text.endswith("}"):
        end = text.rfind("}")
        if end != -1:
            text = text[: end + 1]
    text = re.sub(r",\s*}", "}", text)
    text = re.sub(r",\s*]", "]", text)
    # Quote repair can mangle valid JSON that contains apostrophes, so it runs only on failure.
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass
    fixed = re.sub(r"(?<=[{,\s])(\s*)'([^']*?)'(\s*):", r'\1"\2"\3:', text)
    fixed = re.sub(r":\s*'([^']*?)'(\s*[,}])", r': "\1"\2', fixed)
    return fixed


def _is_timeout(exc: BaseException) -> bool:
    """Whether a request error is the client's own timeout expiring."""
    return isinstance(exc, (openai.APITimeoutError, asyncio.TimeoutError))


def _is_transient(exc: BaseException) -> bool:
    """Whether a request error is worth resending unchanged."""
    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ),
    ):
        return True
    # Some proxies wrap upstream throttling in another status; the message still says so.
    text = str(exc).lower()
    return any(code in text for code in ("429", "503", "rate limit", "timed out", "timeout"))


def _retry_after_s(exc: BaseException) -> Optional[float]:
    """The server's Retry-After hint in seconds, when the error carries one."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class _EmptyReply(Exception):
    """The server answered with neither content nor reasoning text."""


class JudgeClient:
    """Async client for one judge.

    Create one per judge and share it across every request to that judge, so
    :attr:`JudgeConfig.max_concurrent` caps the total load on the endpoint. Use it as an async
    context manager, or call :meth:`close` when done.

    Args:
        config: The judge's endpoint and sampling settings.
        api_key: API key; read from ``config.api_key_env`` when omitted.
        openai_client: A pre-built ``openai.AsyncOpenAI`` (or compatible) client; built from
            ``config`` when omitted. Mainly for tests.
    """

    def __init__(
        self,
        config: JudgeConfig,
        api_key: Optional[str] = None,
        openai_client: Any = None,
    ):
        self.config = config
        key = api_key if api_key is not None else os.environ.get(config.api_key_env, "")
        # Local servers ignore the key, but the SDK refuses to build without one.
        self._client = openai_client or openai.AsyncOpenAI(
            api_key=key or "EMPTY",
            base_url=config.base_url,
            timeout=config.timeout,
            # Retries are ours (see _send): the SDK's own would stack under them.
            max_retries=0,
        )
        self._semaphore = asyncio.Semaphore(config.max_concurrent)

    async def __aenter__(self) -> "JudgeClient":
        """Enter the context; the client is ready on construction."""
        return self

    async def __aexit__(self, *exc_info) -> None:
        """Close the underlying HTTP client."""
        await self.close()

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()

    def request(self, messages: list) -> JudgeRequest:
        """Build a request with this judge's model and sampling settings.

        Args:
            messages: Chat messages, ``[{"role": ..., "content": ...}, ...]``.

        Returns:
            The request.
        """
        c = self.config
        return JudgeRequest(
            model=c.model,
            messages=tuple(dict(m) for m in messages),
            temperature=c.temperature,
            max_tokens=c.max_tokens,
            seed=c.seed,
            extra_body=dict(c.extra_body),
            token_limit_param=c.token_limit_param,
        )

    async def complete_json(self, request: JudgeRequest) -> JudgeResponse:
        """Send a request and return its answer parsed as JSON.

        When the server rejects the request as too long for its window, it is sent once more
        with no reply limit, so the server gives the reply whatever the prompt leaves of the
        window. Only if that also overflows does the prompt itself not fit.

        Args:
            request: The request.

        Returns:
            The parsed answer.

        Raises:
            JudgeContextOverflow: If the prompt does not fit the window even with no reply limit.
            JudgeInvalidJSON: If no answer parsed after the correction rounds.
            JudgeUnavailable: If the endpoint failed every transport retry or rejected the
                request for another reason.
        """
        attempts = []
        try:
            try:
                return await self._complete_json(request, False, attempts)
            except JudgeContextOverflow:
                if request.max_tokens is None:
                    raise
            return await self._complete_json(request.with_max_tokens(None), True, attempts)
        except JudgeError as exc:
            exc.attempts = tuple(attempts)
            raise

    async def _complete_json(
        self, request: JudgeRequest, unlimited_retry: bool, attempts: list
    ) -> JudgeResponse:
        """Ask, parse, and run the JSON correction rounds; see :meth:`complete_json`.

        Every HTTP request is appended to ``attempts``.
        """
        messages = [dict(m) for m in request.messages]
        for corrections in range(JSON_CORRECTIONS + 1):
            raw_text = await self._send(request, messages, attempts, corrections, unlimited_retry)
            try:
                parsed = json.loads(clean_json_text(raw_text))
            except json.JSONDecodeError:
                attempts[-1] = replace(attempts[-1], error="invalid_json")
                if corrections == JSON_CORRECTIONS:
                    raise JudgeInvalidJSON(
                        f"{self.config.name}: answer is not valid JSON after "
                        f"{JSON_CORRECTIONS} corrections"
                    ) from None
                logger.info("%s: answer is not valid JSON, asking again", self.config.name)
                messages.append({"role": "assistant", "content": raw_text})
                messages.append({"role": "user", "content": JSON_CORRECTION_MESSAGE})
                continue
            return JudgeResponse(
                parsed=parsed,
                raw_text=raw_text,
                corrections=corrections,
                unlimited_retry=unlimited_retry,
                attempts=tuple(attempts),
            )
        raise AssertionError("unreachable")  # the loop returns or raises

    async def _send(
        self,
        request: JudgeRequest,
        messages: list,
        attempts: list,
        correction: int,
        no_reply_limit: bool,
    ) -> str:
        """One answer for ``messages``, with transport retries.

        Every HTTP request is appended to ``attempts`` as an :class:`Attempt`.

        Returns:
            The answer text.

        Raises:
            JudgeContextOverflow: If the server rejects the prompt as too long.
            JudgeTimeout: If the request timed out (not resent).
            JudgeEmptyReply: If every retry returned no text.
            JudgeUnavailable: If every retry failed, or the server rejected the request for a
                reason a retry cannot fix.
        """
        kwargs = {"model": request.model, "messages": messages}
        if request.max_tokens is not None:
            kwargs[request.token_limit_param] = request.max_tokens
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.seed is not None:
            kwargs["seed"] = request.seed
        if request.extra_body:
            # vLLM and most proxies read non-standard sampling fields from the request body.
            kwargs["extra_body"] = request.extra_body

        allowed = self.config.max_transport_retries + 1
        name = self.config.name
        for attempt in range(allowed):
            started = None
            try:
                async with self._semaphore:
                    started = time.monotonic()
                    resp = await self._client.chat.completions.create(**kwargs)
                latency = round(time.monotonic() - started, 3)
                raw_text = _reply_text(resp)
                attempts.append(
                    Attempt(
                        latency,
                        _usage(resp),
                        None if raw_text else "empty_reply",
                        correction,
                        no_reply_limit,
                    )
                )
                if not raw_text:
                    raise _EmptyReply()
                return raw_text
            except Exception as exc:
                if not isinstance(exc, _EmptyReply):
                    latency = round(time.monotonic() - started, 3) if started is not None else 0.0
                    kind = (
                        "context_overflow"
                        if is_context_overflow(exc)
                        else "timeout" if _is_timeout(exc) else type(exc).__name__
                    )
                    attempts.append(
                        Attempt(latency, _usage(None), kind, correction, no_reply_limit)
                    )
                if is_context_overflow(exc):
                    raise JudgeContextOverflow(f"{name}: {exc}") from exc
                if _is_timeout(exc):
                    raise JudgeTimeout(f"{name}: no answer within {self.config.timeout}s") from exc
                if not (isinstance(exc, _EmptyReply) or _is_transient(exc)):
                    raise JudgeUnavailable(f"{name}: request rejected: {exc}") from exc
                if attempt == allowed - 1:
                    if isinstance(exc, _EmptyReply):
                        raise JudgeEmptyReply(
                            f"{name}: empty reply on all {allowed} attempts"
                        ) from exc
                    raise JudgeUnavailable(
                        f"{name}: gave up after {allowed} attempts ({exc!r})"
                    ) from exc
                # Exponential backoff with full jitter, capped at a minute, unless the server
                # says how long to wait. Jitter keeps concurrent requests from retrying in step.
                wait = _retry_after_s(exc) or random.uniform(0, min(60.0, 2.0**attempt))
                logger.warning(
                    "%s: transient failure (attempt %d of %d), retrying in %.1fs: %r",
                    self.config.name,
                    attempt + 1,
                    allowed,
                    wait,
                    exc,
                )
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")  # the loop returns or raises


def _usage(resp: Any) -> dict:
    """Token counts a completion reports; ``None`` for any the server left out.

    Reasoning tokens come from ``usage.completion_tokens_details.reasoning_tokens`` (the OpenAI
    field); servers that do not fill it give ``None``.
    """
    usage = getattr(resp, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
    }


def _reply_text(resp: Any) -> str:
    """The answer text of a chat completion.

    Reasoning models served by vLLM sometimes put everything in the reasoning field and leave
    ``content`` empty; the reasoning text is used then, since it ends with the JSON answer.

    Args:
        resp: A chat completion.

    Returns:
        The stripped text, or ``""`` when the reply carries none.
    """
    msg = resp.choices[0].message
    text = (getattr(msg, "content", None) or "").strip()
    if text:
        return text
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    return reasoning.strip()
