"""Deterministically sniff the delimiter and header row of tabular text.

``sniff_dialect(sample)`` inspects a text sample and reports which of the
candidate delimiters (comma, tab, semicolon, pipe) splits it into rows most
consistently, and whether its first row looks like a header.  Nothing is read
from disk or the network and no randomness or clock is consulted: the result
depends only on the sample text.

Delimiter detection
-------------------
Each candidate is applied with the standard :mod:`csv` reader (double-quote
aware, so delimiters inside quoted fields do not count).  Blank rows are
ignored.  A candidate is viable when its most common field count is at least
two.  The candidate with the highest consistency (share of rows having the
modal field count) wins; ties prefer more columns, then the order of
:data:`DELIMITERS`.  When no candidate is viable the delimiter is ``None``.

Header detection
----------------
A sample has a header when it has at least two rows and some column whose
first-row cell is non-numeric has only numeric values in every later row.

Errors
------
``TypeError`` when ``sample`` is not a string.  ``ValueError`` when it is
empty or contains only whitespace.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass
from typing import Final

__all__ = ["DELIMITERS", "DialectSniffResult", "sniff_dialect"]

#: Candidate delimiters, in tie-break priority order.
DELIMITERS: Final[tuple[str, ...]] = (",", "\t", ";", "|")

_NUMERIC: Final = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


@dataclass(frozen=True)
class DialectSniffResult:
    """Outcome of :func:`sniff_dialect`.

    ``delimiter`` is ``None`` when no candidate splits the sample into two or
    more fields; ``column_count`` is ``0`` in that case.
    """

    delimiter: str | None
    has_header: bool
    column_count: int


def sniff_dialect(sample: str) -> DialectSniffResult:
    """Return the detected delimiter, header flag and column count of ``sample``.

    Raises ``TypeError`` for a non-string sample and ``ValueError`` for an
    empty or whitespace-only sample.
    """
    if not isinstance(sample, str):
        raise TypeError(f"sample must be a string, got {type(sample).__name__}")
    if not sample.strip():
        raise ValueError("sample must contain non-blank text")

    best_key: tuple[float, int, int] | None = None
    best: DialectSniffResult = DialectSniffResult(None, False, 0)
    best_rows: list[list[str]] = []
    for priority, delimiter in enumerate(DELIMITERS):
        rows = _parse(sample, delimiter)
        if not rows:
            continue
        counts = Counter(len(row) for row in rows)
        mode_width, mode_count = max(counts.items(), key=lambda item: (item[1], item[0]))
        if mode_width < 2:
            continue
        key = (-mode_count / len(rows), -mode_width, priority)
        if best_key is None or key < best_key:
            best_key = key
            best = DialectSniffResult(delimiter, False, mode_width)
            best_rows = rows

    if best.delimiter is None:
        return best
    return DialectSniffResult(best.delimiter, _has_header(best_rows), best.column_count)


def _parse(sample: str, delimiter: str) -> list[list[str]]:
    """Return the non-blank rows of ``sample`` parsed with ``delimiter``."""
    try:
        reader = csv.reader(io.StringIO(sample), delimiter=delimiter)
        return [row for row in reader if any(cell.strip() for cell in row)]
    except csv.Error:
        return []


def _is_numeric(cell: str) -> bool:
    """Return ``True`` when ``cell`` is a plain decimal or scientific number."""
    return _NUMERIC.fullmatch(cell.strip()) is not None


def _has_header(rows: list[list[str]]) -> bool:
    """Return ``True`` when the first row names columns that hold numbers below."""
    if len(rows) < 2:
        return False
    header, body = rows[0], rows[1:]
    for index, cell in enumerate(header):
        if not cell.strip() or _is_numeric(cell):
            continue
        column = [row[index] for row in body if len(row) > index]
        if column and all(_is_numeric(value) for value in column):
            return True
    return False
