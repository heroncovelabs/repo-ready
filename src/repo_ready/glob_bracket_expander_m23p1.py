"""Safe, non-recursive brace expansion for glob-style patterns.

Supported syntax:

* ``{a,b,c}`` -- comma-separated alternatives, emitted in written order.
  Empty alternatives are allowed (``x{,y}`` gives ``x`` and ``xy``).
* ``{1..5}`` / ``{5..1}`` / ``{1..9..2}`` -- inclusive integer ranges with an
  optional step (its sign is ignored; direction follows the endpoints).  If
  either endpoint has a leading zero (``{01..10}``) values are zero-padded to
  the widest endpoint.
* ``{a..e}`` / ``{Z..V..2}`` -- inclusive ranges over single ASCII letters of
  the same case.
* ``\\`` escapes the next character, so ``\\{``, ``\\}``, ``\\,`` and ``\\\\``
  are literal.

Several groups in one pattern expand as a cartesian product, left to right.
Nested groups, unbalanced braces and groups that are neither a list nor a range
raise :class:`BraceExpansionError`.  The total number of results is computed
before anything is generated, and :class:`ExpansionLimitError` is raised when
it exceeds ``max_expansions``, so oversized ranges never get materialised.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product

DEFAULT_MAX_EXPANSIONS = 1024

_INT_RANGE_RE = re.compile(r"^(-?\d+)\.\.(-?\d+)(?:\.\.(-?\d+))?$")
_CHAR_RANGE_RE = re.compile(r"^([A-Za-z])\.\.([A-Za-z])(?:\.\.(-?\d+))?$")
_LEADING_ZERO_RE = re.compile(r"^-?0\d")


class BraceExpansionError(ValueError):
    """Raised when a brace pattern is malformed or unsupported."""


class ExpansionLimitError(BraceExpansionError):
    """Raised when a pattern would produce more than the allowed results."""


@dataclass(frozen=True)
class _RangeGroup:
    """Lazily formatted inclusive range; ``len`` is O(1)."""

    values: range
    is_char: bool
    width: int

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self) -> Iterator[str]:
        for value in self.values:
            yield chr(value) if self.is_char else f"{value:0{self.width}d}"


_Segment = tuple[str, ...] | _RangeGroup


def expand_braces(
    pattern: str, *, max_expansions: int = DEFAULT_MAX_EXPANSIONS
) -> list[str]:
    """Expand every brace group in ``pattern`` into an ordered list of strings.

    Raises :class:`TypeError` for non-string patterns or non-integer limits,
    :class:`BraceExpansionError` for malformed patterns or a limit below 1, and
    :class:`ExpansionLimitError` when the result count exceeds the limit.
    """
    segments = _parse(pattern)
    _check_count(segments, max_expansions)
    return ["".join(parts) for parts in product(*segments)]


def count_expansions(pattern: str) -> int:
    """Return how many strings ``pattern`` expands to without generating them."""
    return math.prod(len(segment) for segment in _parse(pattern))


def _check_count(segments: list[_Segment], max_expansions: int) -> None:
    if not isinstance(max_expansions, int) or isinstance(max_expansions, bool):
        raise TypeError(
            f"max_expansions must be an int, got {type(max_expansions).__name__}"
        )
    if max_expansions < 1:
        raise BraceExpansionError(
            f"max_expansions must be at least 1, got {max_expansions}"
        )
    total = 1
    for segment in segments:
        total *= len(segment)
        if total > max_expansions:
            raise ExpansionLimitError(
                f"pattern expands to more than {max_expansions} results"
            )


def _parse(pattern: str) -> list[_Segment]:
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be a str, got {type(pattern).__name__}")
    segments: list[_Segment] = []
    literal: list[str] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            literal.append(_escaped(pattern, index))
            index += 2
        elif char == "{":
            if literal:
                segments.append(("".join(literal),))
                literal = []
            group, index = _parse_group(pattern, index)
            segments.append(group)
        elif char == "}":
            raise BraceExpansionError(f"unmatched '}}' at position {index}")
        else:
            literal.append(char)
            index += 1
    if literal or not segments:
        segments.append(("".join(literal),))
    return segments


def _parse_group(pattern: str, start: int) -> tuple[_Segment, int]:
    """Parse the group opening at ``start``; return it and the index after ``}``."""
    alternatives: list[str] = []
    current: list[str] = []
    has_escape = False
    index = start + 1
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            current.append(_escaped(pattern, index))
            has_escape = True
            index += 2
        elif char == "{":
            raise BraceExpansionError(
                f"nested brace group at position {index} is not supported"
            )
        elif char == ",":
            alternatives.append("".join(current))
            current = []
            index += 1
        elif char == "}":
            alternatives.append("".join(current))
            body = pattern[start + 1 : index]
            return _build_group(alternatives, body, has_escape, start), index + 1
        else:
            current.append(char)
            index += 1
    raise BraceExpansionError(f"unclosed '{{' at position {start}")


def _build_group(
    alternatives: list[str], body: str, has_escape: bool, start: int
) -> _Segment:
    if len(alternatives) > 1:
        return tuple(alternatives)
    if not has_escape:
        group = _parse_range(body, start)
        if group is not None:
            return group
    raise BraceExpansionError(
        f"brace group at position {start} must contain ',' or a '..' range: "
        f"{{{body}}}"
    )


def _parse_range(body: str, start: int) -> _RangeGroup | None:
    if match := _INT_RANGE_RE.match(body):
        first_text, last_text, step_text = match.groups()
        first, last = int(first_text), int(last_text)
        padded = any(_LEADING_ZERO_RE.match(t) for t in (first_text, last_text))
        width = max(len(first_text), len(last_text)) if padded else 0
        return _RangeGroup(_inclusive(first, last, step_text, start), False, width)
    if match := _CHAR_RANGE_RE.match(body):
        first_char, last_char, step_text = match.groups()
        if first_char.islower() != last_char.islower():
            raise BraceExpansionError(
                f"character range at position {start} mixes letter case: {{{body}}}"
            )
        values = _inclusive(ord(first_char), ord(last_char), step_text, start)
        return _RangeGroup(values, True, 0)
    return None


def _inclusive(first: int, last: int, step_text: str | None, start: int) -> range:
    step = abs(int(step_text)) if step_text is not None else 1
    if step == 0:
        raise BraceExpansionError(f"range step at position {start} must not be 0")
    if first <= last:
        return range(first, last + 1, step)
    return range(first, last - 1, -step)


def _escaped(pattern: str, index: int) -> str:
    if index + 1 >= len(pattern):
        raise BraceExpansionError(f"trailing backslash at position {index}")
    return pattern[index + 1]
