"""Deterministic delimiter and header detection for small tabular text samples.

Only four delimiters are considered: comma, tab, semicolon and pipe. Every
decision is made from simple counts over the parsed rows, and ties are broken
by the fixed order of :data:`DELIMITERS`, so the same sample always yields the
same result.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass

DELIMITERS: tuple[str, ...] = (",", "\t", ";", "|")

_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


class DialectError(ValueError):
    """Raised when a sample cannot be interpreted as delimited text."""


@dataclass(frozen=True)
class Dialect:
    """Result of sniffing a sample."""

    delimiter: str
    has_header: bool
    column_count: int


@dataclass(frozen=True)
class _Candidate:
    delimiter: str
    consistency: float
    column_count: int


def _require_text(sample: object) -> str:
    if not isinstance(sample, str):
        raise TypeError(f"sample must be str, got {type(sample).__name__}")
    if not sample.strip():
        raise DialectError("sample is empty")
    return sample


def _require_delimiter(delimiter: object) -> str:
    if not isinstance(delimiter, str) or delimiter not in DELIMITERS:
        raise DialectError(f"unsupported delimiter: {delimiter!r}")
    return delimiter


def _parse_rows(sample: str, delimiter: str) -> list[list[str]]:
    """Parse ``sample`` with ``delimiter``, dropping blank lines."""
    reader = csv.reader(io.StringIO(sample), delimiter=delimiter, strict=True)
    try:
        return [row for row in reader if any(cell.strip() for cell in row)]
    except csv.Error as exc:
        raise DialectError(f"malformed sample for delimiter {delimiter!r}: {exc}") from exc


def _evaluate(sample: str, delimiter: str) -> _Candidate | None:
    try:
        rows = _parse_rows(sample, delimiter)
    except DialectError:
        return None
    if not rows:
        return None
    counts = Counter(len(row) for row in rows)
    # Most common width; ties go to the wider layout for determinism.
    column_count, frequency = max(counts.items(), key=lambda item: (item[1], item[0]))
    if column_count < 2:
        return None
    return _Candidate(delimiter, frequency / len(rows), column_count)


def _best_candidate(text: str) -> _Candidate:
    best: _Candidate | None = None
    for delimiter in DELIMITERS:
        candidate = _evaluate(text, delimiter)
        if candidate is None:
            continue
        if best is None or (candidate.consistency, candidate.column_count) > (
            best.consistency,
            best.column_count,
        ):
            best = candidate
    if best is None:
        raise DialectError("could not determine delimiter")
    return best


def sniff_delimiter(sample: str) -> str:
    """Return the delimiter that splits ``sample`` into the most consistent columns.

    Candidates are ranked by the share of rows matching the most common column
    count, then by that column count, then by their position in
    :data:`DELIMITERS`. Raises :class:`DialectError` if no candidate yields at
    least two columns.
    """
    return _best_candidate(_require_text(sample)).delimiter


def _is_number(value: str) -> bool:
    return _NUMBER_RE.fullmatch(value.strip()) is not None


def _column_vote(header_cell: str, body_cells: list[str]) -> int:
    """Return +1 if the column suggests a header, -1 if it suggests data, else 0."""
    if not body_cells:
        return 0
    if all(_is_number(cell) for cell in body_cells):
        return -1 if _is_number(header_cell) else 1
    lengths = {len(cell) for cell in body_cells}
    if len(lengths) == 1:
        return -1 if len(header_cell) in lengths else 1
    return 0


def detect_header(sample: str, delimiter: str) -> bool:
    """Return whether the first row of ``sample`` looks like a header row.

    Each column votes by comparing the first-row cell with the cells below it:
    a non-numeric cell above an all-numeric column, or a cell whose length
    differs from a fixed-length column, counts for a header; the opposite counts
    against. A header is reported when the vote total is positive. Samples with
    fewer than two rows never have a header.
    """
    text = _require_text(sample)
    rows = _parse_rows(text, _require_delimiter(delimiter))
    if len(rows) < 2:
        return False
    header, body = rows[0], rows[1:]
    if any(not cell.strip() for cell in header):
        return False
    score = 0
    for index, header_cell in enumerate(header):
        body_cells = [row[index] for row in body if index < len(row) and row[index].strip()]
        score += _column_vote(header_cell, body_cells)
    return score > 0


def sniff(sample: str) -> Dialect:
    """Detect the delimiter, header presence and column count of ``sample``."""
    text = _require_text(sample)
    candidate = _best_candidate(text)
    return Dialect(
        delimiter=candidate.delimiter,
        has_header=detect_header(text, candidate.delimiter),
        column_count=candidate.column_count,
    )
