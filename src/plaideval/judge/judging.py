# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""One judge's answers on one response: batching, calls and answer parsing.

:func:`judge_response` sends a response's ``method: "judge"`` verifiers to one judge and returns
one :class:`JudgeAnswer` per verifier. The protocol:

* **Batches** of :data:`CRITERIA_PER_CALL` criteria, in the verifiers' shipped order, sent
  concurrently. Each batch is one call with its own ``C1..Cn`` labels.
* **Context overflow** (the prompt does not fit the judge's window even with no reply limit): the
  batch is halved and each half retried; a single criterion that still overflows gets no verdict,
  because then the response itself is what does not fit.
* **Answers** join to criteria by the echoed label only. An answer with an unknown label is
  ignored; a criterion no answer names gets no verdict. (The prompt shows no other name for a
  criterion, so there is nothing else a judge could echo.)
* **Per judge, not applicable is a fail** unless the criterion grants it
  (:func:`plaideval.scoring.resolve_judge_answer`). The judge's own ``applicable`` flag is kept,
  because on benchmarks that drop not-applicable checks it is voted across judges.
* **Errors**: an answer that never parsed as JSON, a request that timed out and a reply that
  stayed empty each leave their batch without verdicts (a property of that call, which scoring
  counts as a fail). A judge the client could not reach at all raises
  :class:`~plaideval.judge.JudgeUnavailable` instead, so an outage is never scored as failing
  responses.
* **Calls**: every call (one batch sent once, with its retries and correction rounds) gets a
  random ``call_id``. Each answer carries the id of the call that produced it, and callers that
  pass a ``calls`` list get one :class:`Call` per call, for the call log.
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, replace
from typing import Any, Optional

from ..scoring import grants_vacuous_pass, resolve_judge_answer
from .client import (
    JudgeClient,
    JudgeContextOverflow,
    JudgeEmptyReply,
    JudgeInvalidJSON,
    JudgeTimeout,
)
from .prompt import build_messages, labels

logger = logging.getLogger(__name__)

#: Criteria per judge call. Part of the protocol: a criterion's verdict can depend on what else is
#: in its call, so changing the batch size changes scores.
CRITERIA_PER_CALL = 25

#: ``JudgeAnswer.error`` values: why a criterion has no verdict.
NO_ANSWER = "no_answer"
CONTEXT_EXCEEDED = "judge_context_exceeded"
INVALID_JSON = "judge_invalid_json"
JUDGE_TIMEOUT = "judge_timeout"
JUDGE_EMPTY = "judge_empty"

#: Errors whose items ``retry_errors`` judges again.
RETRYABLE_ERRORS = (JUDGE_TIMEOUT, JUDGE_EMPTY)


@dataclass(frozen=True)
class Call:
    """One judge call: a batch of criteria sent once, with every HTTP request it took.

    Attributes:
        call_id: Random UUID; the answers it produced carry the same id.
        verifier_ids: The batch's verifiers, in prompt order.
        attempts: Every HTTP request (:class:`~plaideval.judge.client.Attempt`), in order.
        error: Why the call gave no verdicts (:data:`CONTEXT_EXCEEDED`, :data:`INVALID_JSON`,
            :data:`JUDGE_TIMEOUT`, :data:`JUDGE_EMPTY`), or ``None``.
    """

    call_id: str
    verifier_ids: tuple
    attempts: tuple
    error: Optional[str] = None


@dataclass(frozen=True)
class JudgeAnswer:
    """One judge's answer on one criterion.

    Attributes:
        verifier_id: The verifier's ``verifier_id``.
        verdict: The verdict after the not-applicable rule, or ``None`` when there is none.
        applicable: The judge's ``applicable`` flag, or ``None`` when it gave none.
        reasoning: The judge's explanation.
        evidence: The judge's quote or location.
        error: Why there is no verdict (:data:`NO_ANSWER`, :data:`CONTEXT_EXCEEDED`,
            :data:`INVALID_JSON`, :data:`JUDGE_TIMEOUT`, :data:`JUDGE_EMPTY`), or ``None``.
        call_id: The call that produced it, or ``None`` when no call was made.
    """

    verifier_id: str
    verdict: Optional[bool]
    applicable: Optional[bool] = None
    reasoning: str = ""
    evidence: str = ""
    error: Optional[str] = None
    call_id: Optional[str] = None


def _as_text(value: Any) -> str:
    """Coerce a judge-supplied text field to a string (a list of quotes is joined)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "; ".join(_as_text(v) for v in value)
    return str(value)


def _as_bool(value: Any) -> bool:
    """Coerce a judge-supplied verdict to a bool.

    ``bool("false")`` is True, so strings are read for their meaning instead.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "no", "0", "off", "")
    return bool(value)


def parse_answers(parsed: Any, batch: list) -> list:
    """Join a judge's JSON answer to the criteria of its call.

    Args:
        parsed: The judge's parsed JSON (``{"criteria": [...]}``).
        batch: The call's verifiers, in prompt order (criterion ``i`` is ``C{i + 1}``).

    Returns:
        One :class:`JudgeAnswer` per verifier in ``batch``, in order.
    """
    by_label = dict(zip(labels(len(batch)), batch))
    found = {}
    items = parsed.get("criteria", []) if isinstance(parsed, dict) else []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        label = item.get("criterion") or ""
        verifier = by_label.get(label)
        if verifier is None:
            logger.debug("ignoring answer for unknown criterion %r", label)
            continue
        verdict = _as_bool(item.get("verdict", False))
        applicable = item["applicable"] if isinstance(item.get("applicable"), bool) else None
        reasoning = _as_text(item.get("reasoning"))
        description = verifier.get("description", "")
        overridden = resolve_judge_answer(verdict, applicable, description)
        if applicable is False and not grants_vacuous_pass(description):
            reasoning = "[not-applicable overridden: this criterion is unconditional] " + reasoning
        # A label answered twice keeps the last answer, as the reference scorer does.
        found[label] = JudgeAnswer(
            verifier_id=verifier["verifier_id"],
            verdict=overridden,
            applicable=applicable,
            reasoning=reasoning,
            evidence=_as_text(item.get("location") or item.get("evidence")),
        )
    return [
        found.get(label) or JudgeAnswer(v["verifier_id"], None, error=NO_ANSWER)
        for label, v in by_label.items()
    ]


#: Client errors that leave one call without verdicts, with the error each one records.
_CALL_ERRORS = (
    (JudgeInvalidJSON, INVALID_JSON, "answer never parsed as JSON"),
    (JudgeTimeout, JUDGE_TIMEOUT, "no answer within the timeout"),
    (JudgeEmptyReply, JUDGE_EMPTY, "empty reply on every attempt"),
)


async def _judge_batch(
    client: JudgeClient, instruction: str, output: str, batch: list, calls: list
) -> list:
    """Answers for one batch, halving it on context overflow.

    Appends one :class:`Call` per call made to ``calls``.
    """
    call_id = str(uuid.uuid4())
    ids = tuple(v["verifier_id"] for v in batch)
    messages = build_messages(instruction, output, [v.get("description", "") for v in batch])
    try:
        response = await client.complete_json(client.request(messages))
    except JudgeContextOverflow as exc:
        calls.append(Call(call_id, ids, exc.attempts, CONTEXT_EXCEEDED))
        if len(batch) < 2:
            logger.warning("%s: one criterion does not fit the context window", client.config.name)
            return [
                JudgeAnswer(v["verifier_id"], None, error=CONTEXT_EXCEEDED, call_id=call_id)
                for v in batch
            ]
        mid = len(batch) // 2
        halves = await asyncio.gather(
            _judge_batch(client, instruction, output, batch[:mid], calls),
            _judge_batch(client, instruction, output, batch[mid:], calls),
        )
        return halves[0] + halves[1]
    except tuple(cls for cls, _, _ in _CALL_ERRORS) as exc:
        error, why = next((e, w) for cls, e, w in _CALL_ERRORS if isinstance(exc, cls))
        logger.warning("%s: %s; %d criteria get no verdict", client.config.name, why, len(batch))
        calls.append(Call(call_id, ids, exc.attempts, error))
        return [JudgeAnswer(v["verifier_id"], None, error=error, call_id=call_id) for v in batch]
    calls.append(Call(call_id, ids, response.attempts))
    return [replace(a, call_id=call_id) for a in parse_answers(response.parsed, batch)]


async def judge_response(
    client: JudgeClient,
    instruction: str,
    output: str,
    verifiers: list,
    calls: Optional[list] = None,
) -> dict:
    """One judge's answers on every ``method: "judge"`` verifier of one response.

    Args:
        client: The judge.
        instruction: The prompt text the model was given (``Item.prompt``).
        output: The model's response.
        verifiers: The item's verifiers; only ``method: "judge"`` ones are sent.
        calls: When given, one :class:`Call` per call made is appended to it (for the call log).

    Returns:
        ``{verifier_id: JudgeAnswer}`` for every judge verifier; empty when there are none (no
        call is made).

    Raises:
        JudgeUnavailable: If the judge could not be reached or rejected the request.
    """
    calls = [] if calls is None else calls
    criteria = [v for v in verifiers if v.get("method") == "judge"]
    if not criteria:
        return {}
    batches = [
        criteria[i : i + CRITERIA_PER_CALL] for i in range(0, len(criteria), CRITERIA_PER_CALL)
    ]
    results = await asyncio.gather(
        *(_judge_batch(client, instruction, output, b, calls) for b in batches)
    )
    return {a.verifier_id: a for batch in results for a in batch}
