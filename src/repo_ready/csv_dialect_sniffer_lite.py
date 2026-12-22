"""Deterministic delimiter and header sniffing for tabular text samples.

Pure standard library. ``sniff_dialect`` takes a text sample and reports:

- ``delimiter``: one of ``,``, tab, ``;`` or ``|``.
- ``has_header``: True when the first row looks like column names
  (non-numeric cells above columns whose data cells are all numeric, with a
  strict majority of columns voting).
- ``column_count``: the modal number of fields per row for the chosen
  delimiter.
- ``row_count``: the number of non-blank logical rows parsed.

Candidates are ranked by the share of rows matching the modal width, then by
the modal width, then by the fixed order ``,`` > tab > ``;`` > ``|``. The same
sample always yields the same result. Ambiguous samples (for example a
tab-separated file whose text also contains commas) resolve to the earlier
candidate in that order; the sniffer cannot know the author's intent there.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

__all__ = ["CANDIDATE_DELIMITERS", "DialectSniffResult", "sniff_dialect"]

CANDIDATE_DELIMITERS: tuple[str, ...] = (",", "\t", ";", "|")

_NUMERIC_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


@dataclass(frozen=True)
class DialectSniffResult:
    """Result of sniffing a tabular text sample."""

    delimiter: str
    has_header: bool
    column_count: int
    row_count: int


def _parse(sample: str, delimiter: str) -> list[list[str]] | None:
    """Parse ``sample`` with ``delimiter``; ``None`` if the csv module rejects it."""
    try:
        reader = csv.reader(
            io.StringIO(sample, newline=""),
            delimiter=delimiter,
            quotechar='"',
            strict=False,
        )
        return [row for row in reader if any(cell.strip() for cell in row)]
    except csv.Error:
        return None


def _modal_width(rows: list[list[str]]) -> tuple[int, int]:
    """Return ``(width, frequency)`` for the most common row width.

    Ties on frequency go to the wider layout.
    """
    counts = Counter(len(row) for row in rows)
    width, freq = max(counts.items(), key=lambda item: (item[1], item[0]))
    return width, freq


def _cell(row: list[str], index: int) -> str:
    return row[index].strip() if index < len(row) else ""


def _is_numeric(cell: str) -> bool:
    return _NUMERIC_RE.fullmatch(cell.strip()) is not None


def _has_header(rows: list[list[str]], width: int) -> bool:
    """Heuristic header test over the first ``width`` columns."""
    if len(rows) < 2 or width == 0:
        return False
    votes = 0
    for index in range(width):
        head = _cell(rows[0], index)
        body = [_cell(row, index) for row in rows[1:]]
        if not _is_numeric(head) and all(_is_numeric(cell) for cell in body):
            votes += 1
    return votes * 2 > width


def sniff_dialect(sample: str) -> DialectSniffResult:
    """Detect the delimiter and header presence of a tabular text sample.

    Raises ``TypeError`` for non-``str`` input, ``ValueError`` for empty or
    whitespace-only samples, and ``ValueError`` when no candidate delimiter
    yields a consistent layout of at least two columns.
    """
    if not isinstance(sample, str):
        raise TypeError(f"sample must be str, not {type(sample).__name__}")
    if not sample.strip():
        raise ValueError("sample is empty or whitespace-only")

    best_score: tuple[Fraction, int, int] | None = None
    best_delimiter = ""
    best_rows: list[list[str]] = []
    best_width = 0
    for priority, delimiter in enumerate(CANDIDATE_DELIMITERS):
        rows = _parse(sample, delimiter)
        if not rows:
            continue
        width, freq = _modal_width(rows)
        if width < 2:
            continue
        score = (Fraction(freq, len(rows)), width, -priority)
        if best_score is None or score > best_score:
            best_score = score
            best_delimiter = delimiter
            best_rows = rows
            best_width = width

    if best_score is None:
        raise ValueError(
            "no delimiter from ',', tab, ';', '|' yields a consistent "
            "layout of at least two columns"
        )

    return DialectSniffResult(
        delimiter=best_delimiter,
        has_header=_has_header(best_rows, best_width),
        column_count=best_width,
        row_count=len(best_rows),
    )
