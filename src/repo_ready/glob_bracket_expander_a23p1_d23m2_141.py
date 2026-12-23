"""Expand non-recursive brace patterns into ordered lists of strings.

``expand_braces(pattern)`` is a pure, standard-library string expansion; the
file system is never consulted.  Two kinds of brace group are supported:

* a comma list, ``{a,b,c}``, whose alternatives are used verbatim and in the
  order written (empty and repeated alternatives are kept);
* an inclusive integer range, ``{1..5}``, which counts down when the first
  endpoint is larger (``{5..1}``) and accepts negative endpoints.  If either
  endpoint is written with a leading zero (``{08..10}``), every value is
  zero-padded to the width of the longer endpoint, sign included.

Several groups in one pattern combine as a Cartesian product in which the
leftmost group varies slowest.  Text outside braces is copied unchanged.
There is no escape syntax: ``{`` and ``}`` always delimit a group.

The number of results is computed before any of them is built, so an
oversized pattern is refused without allocating its expansion.

Errors
------
``TypeError`` for a non-string ``pattern`` or a non-integer ``max_results``.
``ValueError`` for ``max_results`` below 1, unbalanced or nested braces and a
group that is neither a comma list nor an integer range.
:class:`BraceExpansionLimitError`, a ``ValueError``, when the expansion would
exceed ``max_results``.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable

__all__ = ["DEFAULT_MAX_RESULTS", "BraceExpansionLimitError", "expand_braces"]

DEFAULT_MAX_RESULTS = 1000

_GROUP = re.compile(r"(\{[^{}]*\})")
_RANGE = re.compile(r"(-?[0-9]+)\.\.(-?[0-9]+)")


class BraceExpansionLimitError(ValueError):
    """The pattern would expand to more strings than allowed."""


def expand_braces(pattern: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[str]:
    """Return every string described by ``pattern``, in deterministic order.

    A pattern without braces, including the empty string, expands to itself.

    Raises:
        TypeError: ``pattern`` is not a string or ``max_results`` not an integer.
        ValueError: ``max_results`` is below 1 or ``pattern`` is malformed.
        BraceExpansionLimitError: there would be more than ``max_results``
            strings.
    """
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be a str, got {type(pattern).__name__}")
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise TypeError(f"max_results must be an int, got {type(max_results).__name__}")
    if max_results < 1:
        raise ValueError("max_results must be at least 1")

    # Splitting on a capturing group alternates literals and brace groups.
    parts = _GROUP.split(pattern)
    if any("{" in literal or "}" in literal for literal in parts[::2]):
        raise ValueError(f"unbalanced or nested braces in pattern {pattern!r}")

    groups = [_parse_group(group[1:-1]) for group in parts[1::2]]
    total = 1
    for size, _ in groups:
        total *= size
        if total > max_results:
            raise BraceExpansionLimitError(
                f"pattern expands to more than {max_results} results"
            )

    choices: list[Iterable[str]] = [[literal] for literal in parts[::2]]
    for index, (_, values) in enumerate(groups):
        choices.insert(2 * index + 1, values)
    return ["".join(combination) for combination in itertools.product(*choices)]


def _parse_group(body: str) -> tuple[int, Iterable[str]]:
    """Return the size and the lazily produced values of one brace group."""
    if "," in body:
        alternatives = body.split(",")
        return len(alternatives), alternatives

    match = _RANGE.fullmatch(body)
    if match is None:
        raise ValueError(f"unsupported brace group {{{body}}}")
    first, last = match.groups()
    start, end = int(first), int(last)
    padded = any(len(text) > 1 and text.lstrip("-")[0] == "0" for text in (first, last))
    width = max(len(first), len(last)) if padded else 0
    step = 1 if start <= end else -1
    # ``len(range(...))`` overflows for huge ranges, so the size is computed.
    size = abs(end - start) + 1
    values = (str(number).zfill(width) for number in range(start, end + step, step))
    return size, values
