# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Text matching for the literal checks (keywords, forbidden phrases, openings, closings).

Two problems shape everything here:

* **Raw substring matching misfires.** It finds a term glued inside a larger word ("just" in
  "adjust") and misses a term that differs only by a Unicode dash or space. Both sides are
  normalized and matched on word boundaries instead (:func:`normalize`, :func:`count_term`).
* **Models wrap required lines in markdown.** "Begin with 'Summary:'" is met by
  ``**Summary:** ...`` or ``## Summary:``. Markdown is stripped from the response line, but only
  where the required literal does not itself use it, so a literal that demands bold or a heading
  still needs one (:func:`line_matcher`).
"""

import re
from typing import Callable, Optional

#: A function that puts one response line into the form a required literal is compared in.
LineForm = Callable[[str], str]

# Unicode dashes and minus map to "-"; Unicode spaces and tab map to " ". ASCII "-" is excluded
# from the dash class so the substitution is a no-op on plain text.
_DASHES = re.compile("[‐-―−]")
_SPACES = re.compile("[  -   　\t]+")


def normalize(text: str) -> str:
    """Lowercase ``text`` and unify Unicode dash and space variants.

    Args:
        text: Any text.

    Returns:
        The normalized text.
    """
    return _SPACES.sub(" ", _DASHES.sub("-", text)).lower()


def count_term(text_norm: str, term_norm: str, allow_suffix: bool = False) -> int:
    """Count whole-word occurrences of a term.

    Args:
        text_norm: Text, already passed through :func:`normalize`.
        term_norm: Term or phrase, already passed through :func:`normalize`.
        allow_suffix: Also count the term with a plural or verb ending ("carb" in "carbs").
            Required-keyword checks set it; forbidden-phrase checks do not, since matching a
            variant there would be a false fail.

    Returns:
        Number of non-overlapping matches; 0 for an empty term.
    """
    if not term_norm:
        return 0
    tail = r"(?:e?s|ed|ing|e?d)?" if allow_suffix else ""
    # A boundary applies only at an edge that is a word character. A term that starts or ends
    # with a symbol ("$", "85%") is glued to its value by design ("~$25"), so requiring a
    # non-word neighbour there would count every compliant use as 0.
    lead = r"(?<!\w)" if re.match(r"\w", term_norm) else ""
    trail = rf"{tail}(?!\w)" if re.search(r"\w$", term_norm) else ""
    return len(re.findall(rf"{lead}{re.escape(term_norm)}{trail}", text_norm))


# Markdown a model puts around a line: heading, quote and list prefixes, and inline marks.
_MD_LINE_PREFIX = re.compile(r"^\s*(?:[#>]+\s*|(?:[-*+]|\d+[.)])\s+)*")
_MD_INLINE_MARKS = re.compile(r"\*\*|__|`")
_MD_EMPHASIS = re.compile(r"\*\*|__")
_MD_CODE_MARK = re.compile(r"`")
_MD_HEADING = re.compile(r"^\s*#+\s*")
_WHOLE_BOLD = re.compile(r"\s*(\*\*|__)(.+?)\1\s*")


def line_matcher(required: str) -> tuple:
    """Prepare a required opening or closing literal for line comparison.

    Markdown is stripped from the response line only where ``required`` does not use it: a plain
    ``Summary:`` matches ``**Summary:** ...``, but a required ``**Answer Summary**`` is not met by
    plain ``Answer Summary``. Two exceptions:

    * Backticks never count, on either side (a required fence is written as ```` ```x``` ````,
      which no fence line can match literally).
    * A fully bold literal means "this text, emphasized": the line must be bold or a heading and
      its text must match, wherever the markers sit.

    Args:
        required: The literal from the verifier's params.

    Returns:
        ``(required_form, form)``: the literal in comparison form, and a :data:`LineForm` that
        puts a response line into the same form.
    """
    bold = _WHOLE_BOLD.fullmatch(required)
    if bold:

        def emphasized_text(line: str) -> str:
            """The line's text if it is bold or a heading, else a form that cannot match."""
            rest = _MD_LINE_PREFIX.sub("", line)
            text = normalize(_MD_CODE_MARK.sub("", _MD_EMPHASIS.sub("", rest))).strip()
            if _MD_HEADING.match(line) or rest.lstrip().startswith(("**", "__")):
                return text
            # Not emphasized: NUL guards make the line unable to start or end with the text.
            return f"\0{text}\0"

        return normalize(_MD_CODE_MARK.sub("", bold.group(2))).strip(), emphasized_text

    strip_prefix = not _MD_LINE_PREFIX.match(required).group(0).strip()
    strip_emphasis = not _MD_EMPHASIS.search(required)

    def form(line: str) -> str:
        """The line with the markdown ``required`` does not use stripped, normalized."""
        if strip_prefix:
            line = _MD_LINE_PREFIX.sub("", line)
        if strip_emphasis:
            line = _MD_EMPHASIS.sub("", line)
        return normalize(_MD_CODE_MARK.sub("", line)).strip()

    return normalize(_MD_CODE_MARK.sub("", required)).strip(), form


# A placeholder inside a required literal is a slot the response fills in, not text it repeats:
# "Document: <subject> | Date: <YYYY-MM-DD>" is met by "Document: IAM Audit | Date: 2024-05-22".
# A literal made only of tags ("<thought>", "</answer>") is real text and never takes this path.
_PLACEHOLDER_RE = re.compile(
    r"<[^<>]+>|\[[^\[\]]*[A-Za-z][^\[\]]*\]|\{[^{}]+\}|"
    r"Y{4}[-‐-―/.]M{2}[-‐-―/.]D{2}|M{2}/D{2}/Y{4}|"
    r"\b(?:your\s+name|month\s+year)\b|(?<=:\s)X$|(?:\.\.\.|…)$",
    re.IGNORECASE,
)
_TAGS_ONLY_RE = re.compile(r"(?:\s*</?[A-Za-z][\w-]*>\s*)+")


def _placeholder_pattern(required: str) -> Optional[re.Pattern]:
    """Compile ``required`` into a regex that reads each placeholder as any non-empty text.

    Args:
        required: The literal from the verifier's params.

    Returns:
        A pattern to match against a line in :func:`line_matcher` form, or ``None`` when the
        literal has no placeholder.
    """
    if _TAGS_ONLY_RE.fullmatch(required) or not _PLACEHOLDER_RE.search(required):
        return None
    pieces, pos = [], 0
    for m in _PLACEHOLDER_RE.finditer(required):
        pieces.append(re.escape(normalize(required[pos : m.start()]).strip(" ")))
        pieces.append(r".+?" if m.group(0) not in ("...", "…") else r".*")
        pos = m.end()
    pieces.append(re.escape(normalize(required[pos:]).strip(" ")))
    # Spaces around a slot are optional ("Date: <date>" vs "Date:2024-05-22"), and the rest of
    # the line may follow a trailing slot (the pattern is used with match, not fullmatch).
    return re.compile(r"\s*".join(p for p in pieces if p))


def matches_placeholder(required: str, line: str, form: LineForm) -> bool:
    """Whether ``line`` fills in the placeholders of ``required``.

    Args:
        required: The literal from the verifier's params.
        line: One response line.
        form: The :data:`LineForm` from :func:`line_matcher` for ``required``.

    Returns:
        True when ``required`` has placeholders and ``line`` matches it with them filled.
    """
    pattern = _placeholder_pattern(required)
    return bool(pattern and pattern.match(form(line)))


def is_label(required: str) -> bool:
    """Whether a required closing is a ``"Label:"``, with or without emphasis.

    Args:
        required: The literal, typically already in :func:`line_matcher` form.

    Returns:
        True when the literal, minus inline markdown, ends with a colon.
    """
    return _MD_INLINE_MARKS.sub("", required).rstrip().endswith(":")


def ends_with_labeled_block(output: str, label: str, form: LineForm) -> bool:
    """Whether the response's final block is introduced by ``label``.

    A closing such as "Recommendation: <your recommendation>" reaches the params as its fixed
    part, "Recommendation:", so a suffix match would pass only an empty recommendation. The label
    is met when it starts the final paragraph or the final line.

    Args:
        output: The response.
        label: The label in :func:`line_matcher` form.
        form: The matching :data:`LineForm`.

    Returns:
        True when the first or last line of the final paragraph starts with ``label``.
    """
    paragraphs = [p for p in re.split(r"\n\s*\n", output.strip()) if p.strip()]
    if not paragraphs:
        return False
    lines = [ln for ln in paragraphs[-1].splitlines() if ln.strip()]
    return any(form(ln).startswith(label) for ln in (lines[0], lines[-1]))


def _line_is(required_line: str, line: str) -> bool:
    """Whether ``line`` equals one line of a multi-line literal under the single-line rules."""
    req, form = line_matcher(required_line)
    return form(line) == req or matches_placeholder(required_line, line, form)


def multiline_literal_found(output: str, required: str, opening: bool) -> bool:
    """Match a required opening or closing that spans several lines.

    Blank lines on either side are ignored. The response's first (opening) or last (closing)
    non-empty lines must match the literal's lines in order, each under the single-line rules.
    An opening's last line may continue on the same line. A closing whose last line is a label
    ("Conclusion:") is met when that label starts the response's final block, with its content on
    the same line or on the following lines and no blank line in between.

    Args:
        output: The response.
        required: The multi-line literal.
        opening: True for an opening, False for a closing.

    Returns:
        True when the response starts (or ends) with the literal.
    """
    want = [ln for ln in required.splitlines() if ln.strip()]
    raw = output.strip().splitlines()
    idx = [i for i, ln in enumerate(raw) if ln.strip()]
    if len(want) < 2 or len(idx) < len(want):
        return False
    if opening:
        got = [raw[i] for i in idx[: len(want)]]
        req, form = line_matcher(want[-1])
        return all(map(_line_is, want[:-1], got[:-1])) and (
            form(got[-1]).startswith(req) or matches_placeholder(want[-1], got[-1], form)
        )
    req, form = line_matcher(want[-1])
    if not is_label(want[-1]):
        got = [raw[i] for i in idx[-len(want) :]]
        return all(map(_line_is, want[:-1], got[:-1])) and (
            form(got[-1]).endswith(req) or matches_placeholder(want[-1], got[-1], form)
        )
    # Find the last line that starts with the label; nothing after it may be blank, because the
    # label must introduce the final block.
    for k in range(len(idx) - 1, len(want) - 2, -1):
        i = idx[k]
        if any(not ln.strip() for ln in raw[i:]):
            return False
        if form(raw[i]).startswith(req):
            got = [raw[j] for j in idx[k - len(want) + 1 : k]]
            return all(map(_line_is, want[:-1], got))
    return False
