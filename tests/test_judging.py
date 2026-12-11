# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Judging tests: prompt shape, batching, overflow halving, answer parsing and error mapping.

A fake endpoint reads the criterion labels out of each prompt and answers them, so the tests
exercise the real prompt builder and parser end to end without a model.
"""

import asyncio
import json
import re
from types import SimpleNamespace

import openai
import pytest

from plaideval.judge import (
    JudgeClient,
    JudgeConfig,
    JudgeUnavailable,
    judge_response,
    parse_answers,
)
from plaideval.judge.judging import CONTEXT_EXCEEDED, INVALID_JSON, NO_ANSWER
from plaideval.judge.prompt import SYSTEM_PROMPT, build_user_prompt

try:
    import httpx2 as httpx
except ImportError:
    import httpx


def verifiers(n: int, method: str = "judge", description: str = "Do the thing.") -> list:
    """``n`` synthetic verifiers of one method."""
    return [
        {"verifier_id": f"i:{k}", "method": method, "description": description} for k in range(n)
    ]


def status_error(cls, status: int, message: str):
    """An SDK status error with a real HTTP response."""
    request = httpx.Request("POST", "http://judge.test/v1/chat/completions")
    return cls(message, response=httpx.Response(status, request=request), body=None)


class LabelEchoJudge:
    """A fake endpoint that answers every ``C<n>`` label in the prompt.

    Args:
        verdict: Verdict for every criterion.
        applicable: ``applicable`` value to send, or None to omit it.
        max_criteria: Calls with more criteria than this fail with a context overflow.
        raw: When set, return this text instead of a JSON answer.
    """

    def __init__(self, verdict=True, applicable=None, max_criteria=None, raw=None):
        self.verdict, self.applicable = verdict, applicable
        self.max_criteria, self.raw = max_criteria, raw
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        """Answer one call."""
        user = kwargs["messages"][1]["content"]
        found = re.findall(r"^- id: (C\d+)$", user, re.MULTILINE)
        self.calls.append(found)
        if self.max_criteria is not None and len(found) > self.max_criteria:
            raise status_error(openai.BadRequestError, 400, "maximum context length exceeded")
        if self.raw is not None:
            content = self.raw
        else:
            answers = []
            for label in found:
                a = {"criterion": label, "verdict": self.verdict, "reasoning": "r", "evidence": "e"}
                if self.applicable is not None:
                    a["applicable"] = self.applicable
                answers.append(a)
            content = json.dumps({"criteria": answers})
        message = SimpleNamespace(content=content, reasoning_content="")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    async def close(self):
        """Nothing to release."""


def run(endpoint, items, instruction="Do it.", output="Done."):
    """Judge one response through a client wired to ``endpoint``."""
    cfg = JudgeConfig(name="j", model="m", base_url="http://judge.test/v1", max_transport_retries=0)
    client = JudgeClient(cfg, api_key="k", openai_client=endpoint)
    return asyncio.run(judge_response(client, instruction, output, items))


def test_prompt_shape():
    """Criteria appear in order under C1..Cn labels, with no type line."""
    text = build_user_prompt("Write X.", "X.", ["First.", "Second."])
    assert text.startswith("INSTRUCTION:\nWrite X.\n\nOUTPUT TO EVALUATE:\nX.\n\n---\n")
    assert "- id: C1\n  First.\n\n- id: C2\n  Second.\n\n" in text
    assert "type:" not in text and SYSTEM_PROMPT.endswith("keys: criteria.")


def test_only_judge_verifiers_are_sent():
    """Code verifiers never reach the judge; a response with no judge verifiers makes no call."""
    endpoint = LabelEchoJudge()
    answers = run(endpoint, verifiers(2) + verifiers(3, method="code"))
    assert set(answers) == {"i:0", "i:1"} and endpoint.calls == [["C1", "C2"]]
    endpoint = LabelEchoJudge()
    assert run(endpoint, verifiers(2, method="code")) == {} and endpoint.calls == []


def test_batches_of_25_with_fresh_labels():
    """26 criteria take two calls, each labeled from C1."""
    endpoint = LabelEchoJudge()
    answers = run(endpoint, verifiers(26))
    assert sorted(len(c) for c in endpoint.calls) == [1, 25]
    assert all(c[0] == "C1" for c in endpoint.calls)
    assert all(a.verdict is True for a in answers.values()) and len(answers) == 26


def test_context_overflow_halves_the_batch():
    """A batch that overflows is split until each half fits."""
    endpoint = LabelEchoJudge(max_criteria=3)
    answers = run(endpoint, verifiers(8))
    assert all(a.verdict is True for a in answers.values()) and len(answers) == 8


def test_single_criterion_overflow_has_no_verdict():
    """When even one criterion overflows, the response itself does not fit."""
    answers = run(LabelEchoJudge(max_criteria=0), verifiers(2))
    assert {a.error for a in answers.values()} == {CONTEXT_EXCEEDED}
    assert all(a.verdict is None for a in answers.values())


def test_invalid_json_leaves_the_batch_without_verdicts():
    """An answer that never parses gives its criteria no verdict."""
    answers = run(LabelEchoJudge(raw="no json here"), verifiers(2))
    assert {a.error for a in answers.values()} == {INVALID_JSON}


def test_unreachable_judge_raises():
    """An outage is raised, never scored as failing responses."""

    class Down(LabelEchoJudge):
        async def _create(self, **kwargs):
            raise status_error(openai.AuthenticationError, 401, "bad key")

    endpoint = Down()
    endpoint.chat = SimpleNamespace(completions=SimpleNamespace(create=endpoint._create))
    with pytest.raises(JudgeUnavailable):
        run(endpoint, verifiers(1))


def test_parse_joins_by_label_only():
    """Unknown labels are ignored and unanswered criteria get no verdict."""
    batch = verifiers(2)
    parsed = {
        "criteria": [
            {"criterion": "C2", "verdict": "false", "reasoning": ["a", "b"], "location": "L"},
            {"criterion": "C9", "verdict": True},
            "not a dict",
        ]
    }
    first, second = parse_answers(parsed, batch)
    assert first.verdict is None and first.error == NO_ANSWER
    assert second.verdict is False and second.reasoning == "a; b" and second.evidence == "L"


def test_parse_tolerates_malformed_answers():
    """A missing or mistyped ``criteria`` list yields no verdicts, not an exception."""
    for parsed in ({}, {"criteria": "x"}, ["x"]):
        assert [a.error for a in parse_answers(parsed, verifiers(1))] == [NO_ANSWER]


def test_not_applicable_rule_per_judge():
    """Not applicable fails an unconditional criterion and keeps the flag for voting."""
    unconditional = parse_answers(
        {"criteria": [{"criterion": "C1", "verdict": True, "applicable": False}]}, verifiers(1)
    )[0]
    assert unconditional.verdict is False and unconditional.applicable is False
    assert unconditional.reasoning.startswith("[not-applicable overridden")
    conditional = parse_answers(
        {"criteria": [{"criterion": "C1", "verdict": True, "applicable": False}]},
        verifiers(1, description="If tables appear, number them."),
    )[0]
    assert conditional.verdict is True and conditional.applicable is False


def test_calls_are_logged_and_answers_point_to_them():
    """Each call gets a UUID that its answers carry; a halved batch logs every call it made."""
    endpoint = LabelEchoJudge(max_criteria=3)
    cfg = JudgeConfig(name="j", model="m", base_url="http://judge.test/v1", max_transport_retries=0)
    client = JudgeClient(cfg, api_key="k", openai_client=endpoint)
    calls = []
    answers = asyncio.run(judge_response(client, "Do it.", "Done.", verifiers(6), calls))
    overflowed = [c for c in calls if c.error == CONTEXT_EXCEEDED]
    answered = {c.call_id: c for c in calls if c.error is None}
    assert len(overflowed) == 1 and len(overflowed[0].verifier_ids) == 6
    assert sum(len(c.verifier_ids) for c in answered.values()) == 6
    assert all(answers[v].call_id in answered for v in answers)
    assert all(v in answered[a.call_id].verifier_ids for v, a in answers.items())
    assert len({c.call_id for c in calls}) == len(calls)
