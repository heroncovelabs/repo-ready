"""Safe, non-recursive brace expansion for glob-like patterns.

:func:`expand_braces` turns a pattern such as ``src/{app,lib}/v{1..3}.py``
into an ordered list of strings.  Two kinds of brace group are supported:

* comma lists, ``{a,b,c}``; items may be empty (``x{,-dev}`` gives ``x`` and
  ``x-dev``) and keep their written order and duplicates;
* integer ranges, ``{start..end}`` or ``{start..end..step}``; ranges count
  down when ``start > end``, ``step`` must be a positive integer, and when
  either endpoint is written with a leading zero every value is zero-padded
  to the widest endpoint (``{01..10}`` gives ``01`` ... ``10``).

Several groups in one pattern combine as a cartesian product, with the
leftmost group varying slowest, so output order depends only on the pattern.
Nested groups, unbalanced braces, empty groups and groups that are neither a
list nor a range raise :class:`BraceExpansionError`.  The number of results
is computed before anything is generated, and patterns that would exceed
``max_expansions`` raise :class:`BraceExpansionLimitError`.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

DEFAULT_MAX_EXPANSIONS = 1024

_RANGE_RE = re.compile(r"(-?\d+)\.\.(-?\d+)(?:\.\.(-?\d+))?")


class BraceExpansionError(ValueError):
    """Raised for malformed patterns or invalid arguments."""


class BraceExpansionLimitError(BraceExpansionError):
    """Raised when a pattern would produce more than ``max_expansions`` strings."""

    def __init__(self, count: int, limit: int) -> None:
        self.count = count
        self.limit = limit
        super().__init__(f"pattern expands to {count} strings, exceeding the limit of {limit}")


@dataclass(frozen=True)
class _IntRange:
    """An integer range group, kept lazy so its size is known before expansion."""

    values: range
    width: int

    def __len__(self) -> int:
        return len(self.values)

    def items(self) -> tuple[str, ...]:
        if not self.width:
            return tuple(str(value) for value in self.values)
        return tuple(_pad(value, self.width) for value in self.values)


_Group = tuple[str, ...] | _IntRange


def expand_braces(pattern: str, *, max_expansions: int = DEFAULT_MAX_EXPANSIONS) -> list[str]:
    """Expand every brace group in ``pattern`` into an ordered list of strings.

    A pattern without braces expands to ``[pattern]``.
    """
    _check_limit(max_expansions)
    groups = _parse(pattern)
    count = _count(groups, max_expansions)
    if count > max_expansions:
        raise BraceExpansionLimitError(count, max_expansions)
    materialized = [group.items() if isinstance(group, _IntRange) else group for group in groups]
    return ["".join(parts) for parts in itertools.product(*materialized)]


def count_expansions(pattern: str) -> int:
    """Return how many strings ``pattern`` expands to, without expanding it."""
    groups = _parse(pattern)
    total = 1
    for group in groups:
        total *= len(group)
    return total


def _check_limit(max_expansions: int) -> None:
    if isinstance(max_expansions, bool) or not isinstance(max_expansions, int):
        raise BraceExpansionError("max_expansions must be an integer")
    if max_expansions < 1:
        raise BraceExpansionError("max_expansions must be at least 1")


def _count(groups: list[_Group], max_expansions: int) -> int:
    """Multiply group sizes, stopping as soon as the limit is exceeded."""
    total = 1
    for group in groups:
        total *= len(group)
        if total > max_expansions:
            return total
    return total


def _parse(pattern: str) -> list[_Group]:
    """Split ``pattern`` into literal runs and brace groups, in order."""
    if not isinstance(pattern, str):
        raise BraceExpansionError("pattern must be a string")
    groups: list[_Group] = []
    literal_start = 0
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "}":
            raise BraceExpansionError(f"unmatched '}}' at position {index}")
        if char != "{":
            index += 1
            continue
        close = pattern.find("}", index + 1)
        if close == -1:
            raise BraceExpansionError(f"unmatched '{{' at position {index}")
        body = pattern[index + 1 : close]
        if "{" in body:
            raise BraceExpansionError(f"nested braces are not supported (position {index})")
        if index > literal_start:
            groups.append((pattern[literal_start:index],))
        groups.append(_parse_group(body, index))
        index = close + 1
        literal_start = index
    if literal_start < len(pattern) or not groups:
        groups.append((pattern[literal_start:],))
    return groups


def _parse_group(body: str, position: int) -> _Group:
    if not body:
        raise BraceExpansionError(f"empty brace group at position {position}")
    if "," in body:
        return tuple(body.split(","))
    match = _RANGE_RE.fullmatch(body)
    if match is None:
        raise BraceExpansionError(
            f"brace group {{{body}}} at position {position} is neither a comma list nor an integer range"
        )
    start_text, end_text, step_text = match.groups()
    step = 1 if step_text is None else int(step_text)
    if step < 1:
        raise BraceExpansionError(f"range step must be a positive integer, got {step_text}")
    start, end = int(start_text), int(end_text)
    values = range(start, end + 1, step) if start <= end else range(start, end - 1, -step)
    width = max(len(start_text), len(end_text)) if _zero_padded(start_text) or _zero_padded(end_text) else 0
    return _IntRange(values, width)


def _zero_padded(text: str) -> bool:
    digits = text.lstrip("-")
    return len(digits) > 1 and digits.startswith("0")


def _pad(value: int, width: int) -> str:
    """Zero-pad ``value`` to ``width`` characters, counting a leading minus sign."""
    if value < 0:
        return "-" + str(-value).zfill(width - 1)
    return str(value).zfill(width)
