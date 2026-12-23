"""Safe, non-recursive brace expansion for glob-style patterns.

:func:`expand_braces` turns a pattern such as ``src/{a,b}/test_{1..3}.py`` into
a deterministic, ordered list of strings.  Supported groups are:

* comma lists: ``{a,b,c}`` (items may be empty, ``{a,}`` yields ``a`` and ``""``);
* integer ranges: ``{1..5}``, ``{5..1}``, ``{-2..2}``, ``{0..10..5}``; if either
  endpoint has a leading zero (``{01..10}``) every value is zero-padded to the
  widest endpoint;
* letter ranges: ``{a..e}``, ``{Z..V..2}`` (single ASCII letters of one case).

Groups are never nested and are expanded left to right, so the leftmost group
varies slowest.  Any ``{`` or ``}`` that does not form a valid group raises
:class:`BraceSyntaxError`.  The number of results is computed before anything is
materialised and must not exceed ``max_expansions``; otherwise
:class:`BraceLimitError` is raised.
"""

from __future__ import annotations

import itertools
import re
import string
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

DEFAULT_MAX_EXPANSIONS = 1000

_INT_RANGE = re.compile(r"(-?[0-9]+)\.\.(-?[0-9]+)(?:\.\.(-?[0-9]+))?")
_CHAR_RANGE = re.compile(r"([A-Za-z])\.\.([A-Za-z])(?:\.\.(-?[0-9]+))?")


class BraceExpansionError(ValueError):
    """Base class for brace expansion failures."""


class BraceSyntaxError(BraceExpansionError):
    """Raised when a pattern contains a malformed or unsupported brace group."""


class BraceLimitError(BraceExpansionError):
    """Raised when a pattern would expand to more than the allowed count."""


def expand_braces(
    pattern: str, *, max_expansions: int = DEFAULT_MAX_EXPANSIONS
) -> list[str]:
    """Return every expansion of ``pattern`` in deterministic order.

    Raises :class:`TypeError` for non-string patterns or non-integer limits,
    :class:`ValueError` for a limit below one, :class:`BraceSyntaxError` for
    malformed groups and :class:`BraceLimitError` when the result would hold
    more than ``max_expansions`` strings.
    """
    _validate_limit(max_expansions)
    segments = _parse(pattern)
    total = _product_size(segments)
    if total > max_expansions:
        raise BraceLimitError(
            f"pattern expands to {total} strings, limit is {max_expansions}"
        )
    choices = [_materialise(segment) for segment in segments]
    return ["".join(parts) for parts in itertools.product(*choices)]


def count_expansions(pattern: str) -> int:
    """Return how many strings ``pattern`` expands to without building them."""
    return _product_size(_parse(pattern))


@dataclass(frozen=True)
class _Range:
    """Inclusive range of integer codes rendered to strings by ``render``."""

    start: int
    stop: int
    step: int
    render: Callable[[int], str]

    def __len__(self) -> int:
        return abs(self.stop - self.start) // self.step + 1

    def values(self) -> list[str]:
        direction = 1 if self.stop >= self.start else -1
        codes = range(self.start, self.stop + direction, self.step * direction)
        return [self.render(code) for code in codes]


# A segment is a literal string, a comma list or a range.
_Segment = str | tuple[str, ...] | _Range


def _validate_limit(max_expansions: int) -> None:
    if isinstance(max_expansions, bool) or not isinstance(max_expansions, int):
        raise TypeError(
            f"max_expansions must be an int, got {type(max_expansions).__name__}"
        )
    if max_expansions < 1:
        raise ValueError(f"max_expansions must be at least 1, got {max_expansions}")


def _parse(pattern: str) -> list[_Segment]:
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be a str, got {type(pattern).__name__}")
    segments: list[_Segment] = []
    position = 0
    while position < len(pattern):
        opening = pattern.find("{", position)
        closing = pattern.find("}", position)
        if closing != -1 and (opening == -1 or closing < opening):
            raise BraceSyntaxError(f"unmatched '}}' at index {closing} in {pattern!r}")
        if opening == -1:
            segments.append(pattern[position:])
            break
        if opening > position:
            segments.append(pattern[position:opening])
        if closing == -1:
            raise BraceSyntaxError(f"unmatched '{{' at index {opening} in {pattern!r}")
        body = pattern[opening + 1 : closing]
        if "{" in body:
            raise BraceSyntaxError(
                f"nested braces are not supported at index {opening} in {pattern!r}"
            )
        segments.append(_parse_group(body, opening, pattern))
        position = closing + 1
    return segments


def _parse_group(body: str, index: int, pattern: str) -> _Segment:
    if "," in body:
        return tuple(body.split(","))
    int_match = _INT_RANGE.fullmatch(body)
    if int_match:
        first, last, step_text = int_match.groups()
        width = 0
        if _is_padded(first) or _is_padded(last):
            width = max(len(first), len(last))
        step = _parse_step(step_text, index, pattern)
        return _Range(int(first), int(last), step, partial(_pad, width=width))
    char_match = _CHAR_RANGE.fullmatch(body)
    if char_match:
        first, last, step_text = char_match.groups()
        if (first in string.ascii_lowercase) != (last in string.ascii_lowercase):
            raise BraceSyntaxError(
                f"letter range mixes cases at index {index} in {pattern!r}"
            )
        step = _parse_step(step_text, index, pattern)
        return _Range(ord(first), ord(last), step, chr)
    raise BraceSyntaxError(
        f"brace group {{{body}}} at index {index} in {pattern!r} is neither "
        "a comma list nor a range"
    )


def _parse_step(step_text: str | None, index: int, pattern: str) -> int:
    if step_text is None:
        return 1
    step = abs(int(step_text))
    if step == 0:
        raise BraceSyntaxError(
            f"range step must not be zero at index {index} in {pattern!r}"
        )
    return step


def _is_padded(number: str) -> bool:
    digits = number.lstrip("-")
    return len(digits) > 1 and digits.startswith("0")


def _pad(number: int, width: int) -> str:
    if number < 0:
        return "-" + str(-number).zfill(width - 1)
    return str(number).zfill(width)


def _product_size(segments: list[_Segment]) -> int:
    total = 1
    for segment in segments:
        if not isinstance(segment, str):
            total *= len(segment)
    return total


def _materialise(segment: _Segment) -> list[str]:
    if isinstance(segment, str):
        return [segment]
    if isinstance(segment, tuple):
        return list(segment)
    return segment.values()
