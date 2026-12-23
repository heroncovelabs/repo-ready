"""Deterministic expansion of non-recursive brace patterns.

``expand_braces`` turns a pattern such as ``"file{1..3}.{py,md}"`` into the
ordered list of strings it denotes (``file1.py, file1.md, file2.py, ...``).
Supported brace groups are:

* comma alternatives: ``{a,b,c}`` (empty alternatives such as ``{a,}`` are
  allowed);
* integer sequences: ``{1..5}``, descending ``{5..1}``, with an optional
  step ``{1..10..2}``; a leading zero on either bound zero-pads the output
  to the wider bound (``{01..03}`` -> ``01 02 03``);
* single ASCII letter sequences: ``{a..e}``, ``{E..A..2}``.

Groups are expanded left to right with the leftmost group varying slowest,
matching shell brace expansion.  Braces that do not form a supported group
(for example ``{}`` or ``{a}``) are kept as literal text.  Nested braces,
unbalanced braces and malformed sequences raise
:class:`BraceExpansionError`.

The number of produced strings is computed before anything is materialised
and is capped by ``max_expansions``, so hostile patterns cannot exhaust
memory.  Only the standard library is used.
"""

from __future__ import annotations

import itertools
import re
from typing import Callable, List, Tuple

__all__ = [
    "DEFAULT_MAX_EXPANSIONS",
    "BraceExpansionError",
    "expand_braces",
]

DEFAULT_MAX_EXPANSIONS = 1000

_INT_SEQUENCE = re.compile(r"(-?[0-9]+)\.\.(-?[0-9]+)(?:\.\.(-?[0-9]+))?")
_CHAR_SEQUENCE = re.compile(r"([A-Za-z])\.\.([A-Za-z])(?:\.\.(-?[0-9]+))?")

# A lazily evaluated choice: indices into ``range`` mapped to rendered text.
_Choice = Tuple["range", Callable[[int], str]]


class BraceExpansionError(ValueError):
    """Raised for malformed brace patterns or when the expansion limit is exceeded."""


def expand_braces(pattern: str, *, max_expansions: int = DEFAULT_MAX_EXPANSIONS) -> List[str]:
    """Return the ordered list of strings described by ``pattern``.

    Raises ``TypeError`` for a non-string pattern or a non-integer limit,
    ``ValueError`` for a limit below 1, and :class:`BraceExpansionError` for
    malformed patterns or when more than ``max_expansions`` strings would be
    produced.
    """
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be str, not {type(pattern).__name__}")
    if isinstance(max_expansions, bool) or not isinstance(max_expansions, int):
        raise TypeError(f"max_expansions must be int, not {type(max_expansions).__name__}")
    if max_expansions < 1:
        raise ValueError(f"max_expansions must be at least 1, got {max_expansions}")

    choices = _parse(pattern)

    total = 1
    for values, _ in choices:
        total *= len(values)
        if total > max_expansions:
            raise BraceExpansionError(
                f"brace expansion of {pattern!r} exceeds max_expansions={max_expansions}"
            )

    results: List[str] = []
    for combo in itertools.product(*(values for values, _ in choices)):
        parts = [render(index) for (_, render), index in zip(choices, combo)]
        results.append("".join(parts))
    return results


def _parse(pattern: str) -> List[_Choice]:
    """Split ``pattern`` into literal runs and brace choices, in order."""
    choices: List[_Choice] = []
    literal: List[str] = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "}":
            raise BraceExpansionError(f"unmatched '}}' at position {i} in {pattern!r}")
        if ch != "{":
            literal.append(ch)
            i += 1
            continue
        end = pattern.find("}", i + 1)
        if end == -1:
            raise BraceExpansionError(f"unmatched '{{' at position {i} in {pattern!r}")
        if pattern.find("{", i + 1, end) != -1:
            raise BraceExpansionError(f"nested braces are not supported in {pattern!r}")
        choice = _parse_group(pattern[i + 1 : end], pattern)
        if choice is None:
            literal.append(pattern[i : end + 1])
        else:
            if literal:
                choices.append(_literal("".join(literal)))
                literal = []
            choices.append(choice)
        i = end + 1
    if literal:
        choices.append(_literal("".join(literal)))
    return choices


def _literal(text: str) -> _Choice:
    return range(1), lambda _: text


def _parse_group(body: str, pattern: str) -> _Choice | None:
    """Return the choice for a brace body, or ``None`` if it is not a group."""
    match = _INT_SEQUENCE.fullmatch(body)
    if match is not None:
        start_text, end_text, step_text = match.group(1, 2, 3)
        values = _span(int(start_text), int(end_text), _step(step_text, pattern))
        if _zero_padded(start_text) or _zero_padded(end_text):
            width = max(len(start_text), len(end_text))
            return values, lambda v: f"{v:0{width}d}"
        return values, str

    match = _CHAR_SEQUENCE.fullmatch(body)
    if match is not None:
        start, end = ord(match.group(1)), ord(match.group(2))
        values = _span(start, end, _step(match.group(3), pattern))
        return values, chr

    if ".." in body:
        raise BraceExpansionError(f"invalid sequence expression {{{body}}} in {pattern!r}")
    if "," in body:
        items = body.split(",")
        return range(len(items)), items.__getitem__
    return None


def _step(text: str | None, pattern: str) -> int:
    if text is None:
        return 1
    step = int(text)
    if step == 0:
        raise BraceExpansionError(f"sequence step must be non-zero in {pattern!r}")
    return abs(step)


def _span(start: int, end: int, step: int) -> range:
    if start <= end:
        return range(start, end + 1, step)
    return range(start, end - 1, -step)


def _zero_padded(text: str) -> bool:
    digits = text.lstrip("-")
    return len(digits) > 1 and digits.startswith("0")
