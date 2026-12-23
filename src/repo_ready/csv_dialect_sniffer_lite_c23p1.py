"""Detect the delimiter and header presence of a tabular text sample.

Delimiter detection parses the sample once per candidate with :func:`csv.reader`
(so quoted fields may contain delimiters and line breaks), ignoring blank lines.
A candidate qualifies when its most common field count is at least two and more
than half of the rows have that count.  The candidate with the most consistent
rows wins; ties go to the earliest entry of :data:`DELIMITERS` (tab, pipe,
semicolon, comma), because commas are the most likely to occur inside values,
for example as decimal separators.

Header detection compares the first row with the remaining rows that have the
common field count.  A first row is never a header when it holds a number, date
or ``true``/``false``, a repeated name, or an empty name after the first column.
Otherwise each column casts a vote:

* ``+1`` if every value below is a number, date or boolean;
* ``+1`` if the name is a common column name or a ``snake_case`` identifier;
* ``+1`` if the values below are codes (all uppercase or containing digits) that
  share one length the name does not have;
* ``-1`` if the name is repeated among the values below.

The first row is a header when the votes sum to more than zero.  These are
heuristics: a table of free text with unusual column names is reported as
having no header.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass

__all__ = ["DELIMITERS", "DialectResult", "sniff_dialect"]

DELIMITERS = ("\t", "|", ";", ",")

_NUMBER = re.compile(
    r"[+-]?[$€£]?"
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+|\d+,\d+)"
    r"(?:[eE][+-]?\d+)?%?",
    re.ASCII,
)
_DATE = re.compile(
    r"(?:\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?)?"
    r"|\d{1,2}/\d{1,2}/\d{2,4})",
    re.ASCII,
)
_SNAKE_CASE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+", re.ASCII | re.IGNORECASE)
_BOOLEANS = frozenset({"true", "false", "yes", "no"})
_MISSING = frozenset({"", "na", "n/a", "nan", "null", "none", "-"})
_COMMON_NAMES = frozenset(
    """
    address age amount category city code count country created date
    description email first gender id key label last name notes phone price
    quantity score state status time timestamp title total type updated url
    user username value zip
    """.split()
)


@dataclass(frozen=True)
class DialectResult:
    """Outcome of :func:`sniff_dialect`.

    ``delimiter`` is ``None`` when no candidate qualifies; ``has_header`` is
    then false and ``columns`` is zero.
    """

    delimiter: str | None
    has_header: bool
    columns: int


def _parse(text: str, delimiter: str) -> list[list[str]]:
    """Return the non-blank rows of ``text``, or nothing if it cannot be parsed."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, skipinitialspace=True
    )
    try:
        return [row for row in reader if len(row) > 1 or "".join(row).strip()]
    except csv.Error:
        return []


def _kind(value: str) -> str:
    if _NUMBER.fullmatch(value):
        return "number"
    if _DATE.fullmatch(value):
        return "date"
    if value.lower() in _BOOLEANS:
        return "boolean"
    return "text"


def _column_vote(name: str, values: list[str]) -> int:
    lowered = name.lower()
    present = [v for v in values if v.lower() not in _MISSING]
    if lowered in (v.lower() for v in present):
        return -1
    vote = 0
    if lowered in _COMMON_NAMES or _SNAKE_CASE.fullmatch(name):
        vote += 1
    if present:
        kinds = {_kind(v) for v in present}
        lengths = {len(v) for v in present}
        codes = all(v.isupper() or any(c.isdigit() for c in v) for v in present)
        if "text" not in kinds:
            vote += 1
        elif (
            codes
            and len(present) > 1
            and len(lengths) == 1
            and len(name) not in lengths
        ):
            vote += 1
    return vote


def _has_header(rows: list[list[str]]) -> bool:
    if len(rows) < 2:
        return False
    header, *body = [[cell.strip() for cell in row] for row in rows]
    lowered = [name.lower() for name in header]
    if "" in header[1:] or len(set(lowered)) != len(lowered):
        return False
    if any(
        _kind(name) in ("number", "date") or name in ("true", "false")
        for name in lowered
    ):
        return False
    votes = sum(
        _column_vote(name, [row[index] for row in body])
        for index, name in enumerate(header)
        if name
    )
    return votes > 0


def sniff_dialect(sample: str) -> DialectResult:
    """Detect the delimiter and header presence of ``sample``.

    A leading byte order mark is ignored.  Raises :class:`TypeError` when
    ``sample`` is not a string (decode bytes before calling).
    """
    if not isinstance(sample, str):
        raise TypeError("sample must be str")
    text = sample.removeprefix("\ufeff")

    best: tuple[float, str, list[list[str]]] | None = None
    for delimiter in DELIMITERS:
        rows = _parse(text, delimiter)
        if not rows:
            continue
        counts = Counter(len(row) for row in rows)
        # Break frequency ties towards the wider row, independent of row order.
        width, matching = max(counts.items(), key=lambda item: (item[1], item[0]))
        consistency = matching / len(rows)
        if width < 2 or consistency <= 0.5:
            continue
        if best is None or consistency > best[0]:
            best = (consistency, delimiter, [r for r in rows if len(r) == width])

    if best is None:
        return DialectResult(delimiter=None, has_header=False, columns=0)
    _, delimiter, rows = best
    return DialectResult(
        delimiter=delimiter, has_header=_has_header(rows), columns=len(rows[0])
    )
