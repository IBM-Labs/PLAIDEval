# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Result type, errors and parameter helpers shared by the code checks.

A code check reads one verifier's ``params`` and one response and returns a :class:`CheckResult`.
The helpers here parse and normalize ``params`` the same way for every check, so validation
(:func:`plaideval.verifiers.checks.validate`) and the checks themselves can never disagree about
whether a value is usable.
"""

import re
from dataclasses import dataclass
from typing import Any, Optional


class VerifierSpecError(ValueError):
    """A verifier cannot be checked in code: unknown type, or params its check cannot use.

    Every shipped ``method: "code"`` verifier passes validation, so this signals a malformed
    hand-built verifier or a corrupted data file, never a property of a response.
    """


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one code check on one response.

    Attributes:
        passed: Whether the response satisfies the verifier.
        reasoning: One line explaining the verdict, for reports.
        evidence: A short excerpt or count supporting the verdict.
        parts: Per-part verdicts behind a conjunctive check, or ``None``. Only
            ``schema_paths_required`` sets it (``{key path: present}``); ``passed`` is always the
            AND of the parts.
        error: Set when the check raised on this response. The verdict is then a fail: a check
            that produced no verdict counts as a fail.
    """

    passed: bool
    reasoning: str
    evidence: str
    parts: Optional[dict] = None
    error: Optional[str] = None


def has_value(params: dict, key: str) -> bool:
    """Whether ``params[key]`` is present and non-empty.

    Args:
        params: A verifier's params.
        key: Param name.

    Returns:
        False for a missing key, ``None``, a blank string or an empty list, tuple or dict.
    """
    if not isinstance(params, dict) or key not in params:
        return False
    value = params[key]
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    if isinstance(value, (list, dict, tuple)) and len(value) == 0:
        return False
    return True


def parse_int(value: Any) -> Optional[int]:
    """Parse a bare integer such as ``40`` or ``"40"``.

    Args:
        value: Raw param value.

    Returns:
        The integer, or ``None`` when ``value`` is not a bare integer. Unit-laden strings such as
        ``"40 words"`` are rejected on purpose: units live in their own param.
    """
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def lower(value: Any) -> str:
    """Normalize a free-text enum param (``unit``, ``comparison``, ``scope``) for comparison.

    Args:
        value: Raw param value.

    Returns:
        ``str(value)``, stripped and lowercased; ``""`` for ``None``.
    """
    return str(value if value is not None else "").strip().lower()


#: Units ``response_length_bound`` can measure.
LENGTH_UNITS = frozenset({"words", "sentences", "paragraphs", "chars"})
#: Comparisons ``response_length_bound`` accepts. ``approximate`` allows a 15% band.
LENGTH_COMPARISONS = frozenset({"exactly", "at_most", "at_least", "approximate"})
#: Comparisons the count checks (``keyword_inclusion``, ``character_frequency``) accept.
COUNT_COMPARISONS = frozenset({"exactly", "at_most", "at_least", "less_than"})
#: Values of ``scope``. Only ``whole_response`` is checkable in code: a bound on part of the
#: answer ("each summary under 40 words") is decided by the judges.
RESPONSE_SCOPES = frozenset({"whole_response", "subset"})
#: Formats ``parses_as`` can decide.
PARSEABLE_FORMATS = frozenset({"json", "yaml", "xml", "toml", "python"})
#: Formats ``output_format`` and ``config_format_compliance`` can decide.
STRUCTURED_FORMATS = frozenset({"json", "yaml", "xml", "toml", "csv"})
#: List styles ``list_format`` can decide.
LIST_STYLES = frozenset({"bulleted", "numbered"})
#: Case conventions ``case_convention`` can decide. Sentence case is absent: telling it from
#: title case needs to know which words are proper nouns, which a word-shape check cannot.
CASE_CONVENTIONS = frozenset({"title", "lowercase", "uppercase"})

# Exact synonyms folded onto the vocabularies above, keyed by param name because the same word
# can mean different things for different params. Only true synonyms belong here: "comma
# separated list" is not CSV (one line of values, not a header plus rows).
_ENUM_ALIASES = {
    "format": {
        "yml": "yaml",
        "json object": "json",
        "json array": "json",
        "valid json": "json",
        "csv content": "csv",
        "comma separated values": "csv",
        "comma-separated values": "csv",
        "xml document": "xml",
    },
    "list_style": {
        "bullet": "bulleted",
        "bullets": "bulleted",
        "bullet points": "bulleted",
        "bulleted list": "bulleted",
        "unordered": "bulleted",
        "unordered list": "bulleted",
        "dash": "bulleted",
        "dashes": "bulleted",
        "hyphen": "bulleted",
        "hyphens": "bulleted",
        "unordered_dash": "bulleted",
        "-": "bulleted",
        "*": "bulleted",
        "ordered": "numbered",
        "ordered list": "numbered",
        "numeric": "numbered",
        "numbered list": "numbered",
        "enumerated": "numbered",
    },
    "convention": {
        "title case": "title",
        "titlecase": "title",
        "title_case": "title",
        "capitalized": "title",
        "all caps": "uppercase",
        "all_caps": "uppercase",
        "allcaps": "uppercase",
        "upper": "uppercase",
        "upper case": "uppercase",
        "all lowercase": "lowercase",
        "all_lowercase": "lowercase",
        "lower": "lowercase",
        "lower case": "lowercase",
    },
}

_ENUM_VOCAB = {
    "format": STRUCTURED_FORMATS,
    "list_style": LIST_STYLES,
    "convention": CASE_CONVENTIONS,
}


def normalize_enum(key: str, value: Any) -> str:
    """Map a ``format``, ``list_style`` or ``convention`` value onto its check's vocabulary.

    Args:
        key: ``"format"``, ``"list_style"`` or ``"convention"``.
        value: Raw param value, e.g. ``"Title Case"`` or ``"ordered (1., 2., ...)"``.

    Returns:
        The canonical value (``"title"``, ``"numbered"``, ...), or ``""`` when the value is
        outside the vocabulary and so cannot be checked in code.
    """
    raw = str(value or "").strip().lower().rstrip(".")
    if not raw:
        return ""
    canonical = _ENUM_ALIASES.get(key, {}).get(raw, raw)
    # A leading "ordered" or "unordered" settles a list style however the phrase continues
    # ("unordered bullet list", "ordered_arabic_period", "unordered-hyphens").
    if key == "list_style" and canonical not in LIST_STYLES:
        head = re.split(r"[\s_-]+", raw)[0]
        canonical = {"unordered": "bulleted", "ordered": "numbered"}.get(head, canonical)
    return canonical if canonical in _ENUM_VOCAB.get(key, frozenset()) else ""


def compare(actual: int, bound: int, comparison: str) -> tuple:
    """Apply a count comparison.

    Args:
        actual: Measured count.
        bound: Required count.
        comparison: One of :data:`COUNT_COMPARISONS`; anything else reads as ``at_least``.

    Returns:
        ``(satisfied, phrase)``, where ``phrase`` reads like ``"at least 3"`` for reports.
    """
    if comparison == "exactly":
        return actual == bound, f"exactly {bound}"
    if comparison == "at_most":
        return actual <= bound, f"at most {bound}"
    if comparison == "less_than":
        return actual < bound, f"fewer than {bound}"
    return actual >= bound, f"at least {bound}"
