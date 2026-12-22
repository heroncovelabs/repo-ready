"""Expand safe, non-recursive brace patterns into ordered string lists.

Supported forms: ``{a,b,c}`` lists and ``{1..5}`` / ``{a..e}`` ranges.  A
pattern may hold several groups; results are the cartesian product with the
leftmost group varying slowest.  Duplicates are kept, order is deterministic.

Input is validated fail-closed: nested groups, unbalanced braces, empty
groups or items, single-item groups, malformed ranges and invalid limits
raise :class:`BraceExpansionError`.  The result size is computed before any
string is built and must not exceed ``max_expansions``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_MAX_EXPANSIONS = 1000

_INT_RANGE = re.compile(r"^(-?[0-9]+)\.\.(-?[0-9]+)$")
_CHAR_RANGE = re.compile(r"^([A-Za-z])\.\.([A-Za-z])$")


class BraceExpansionError(ValueError):
    """Raised for malformed patterns or invalid limits."""


@dataclass(frozen=True)
class _Group:
    options: tuple[str, ...]


def _range_size(start: int, end: int) -> int:
    return abs(end - start) + 1


def _expand_range(body: str, max_expansions: int) -> tuple[str, ...]:
    match = _INT_RANGE.match(body)
    if match:
        first, last = match.group(1), match.group(2)
        start, end = int(first), int(last)
        if _range_size(start, end) > max_expansions:
            raise BraceExpansionError(
                f"range {{{body}}} exceeds max_expansions={max_expansions}"
            )
        digits = [s.lstrip("-") for s in (first, last)]
        padded = any(len(d) > 1 and d.startswith("0") for d in digits)
        width = max(len(first), len(last)) if padded else 0
        step = 1 if end >= start else -1
        return tuple(f"{n:0{width}d}" for n in range(start, end + step, step))
    match = _CHAR_RANGE.match(body)
    if match:
        a, b = match.group(1), match.group(2)
        if a.isupper() != b.isupper():
            raise BraceExpansionError(f"mixed-case range {{{body}}}")
        start, end = ord(a), ord(b)
        step = 1 if end >= start else -1
        return tuple(chr(c) for c in range(start, end + step, step))
    raise BraceExpansionError(f"malformed range {{{body}}}")


def _parse_group(body: str, max_expansions: int) -> tuple[str, ...]:
    if body == "":
        raise BraceExpansionError("empty brace group")
    if "," in body:
        items = body.split(",")
        if any(item == "" for item in items):
            raise BraceExpansionError(f"empty item in group {{{body}}}")
        return tuple(items)
    if ".." in body:
        return _expand_range(body, max_expansions)
    raise BraceExpansionError(f"group {{{body}}} needs a comma or a range")


def _tokenize(pattern: str, max_expansions: int) -> list[str | _Group]:
    tokens: list[str | _Group] = []
    literal: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "}":
            raise BraceExpansionError(f"unmatched '}}' at index {i}")
        if ch != "{":
            literal.append(ch)
            i += 1
            continue
        j = i + 1
        while j < n and pattern[j] not in "{}":
            j += 1
        if j >= n:
            raise BraceExpansionError(f"unclosed '{{' at index {i}")
        if pattern[j] == "{":
            raise BraceExpansionError(f"nested braces at index {j}")
        if literal:
            tokens.append("".join(literal))
            literal = []
        tokens.append(_Group(_parse_group(pattern[i + 1 : j], max_expansions)))
        i = j + 1
    if literal:
        tokens.append("".join(literal))
    return tokens


def count_expansions(pattern: str, max_expansions: int = DEFAULT_MAX_EXPANSIONS) -> int:
    """Return how many strings ``pattern`` expands to, enforcing the limit."""
    _check_limit(max_expansions)
    if not isinstance(pattern, str):
        raise BraceExpansionError("pattern must be a str")
    total = 1
    for token in _tokenize(pattern, max_expansions):
        if isinstance(token, _Group):
            total *= len(token.options)
            if total > max_expansions:
                raise BraceExpansionError(
                    f"expansion count exceeds max_expansions={max_expansions}"
                )
    return total


def _check_limit(max_expansions: int) -> None:
    if (
        isinstance(max_expansions, bool)
        or not isinstance(max_expansions, int)
        or max_expansions < 1
    ):
        raise BraceExpansionError("max_expansions must be a positive int")


def expand_braces(
    pattern: str, max_expansions: int = DEFAULT_MAX_EXPANSIONS
) -> list[str]:
    """Expand ``pattern`` into an ordered list of strings."""
    count_expansions(pattern, max_expansions)
    results = [""]
    for token in _tokenize(pattern, max_expansions):
        if isinstance(token, _Group):
            results = [prefix + opt for prefix in results for opt in token.options]
        else:
            results = [prefix + token for prefix in results]
    return results
