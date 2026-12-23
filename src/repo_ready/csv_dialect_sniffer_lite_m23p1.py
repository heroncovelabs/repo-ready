"""Deterministic delimiter and header sniffing for tabular text samples.

Supported delimiters are comma, tab, semicolon and pipe.  Quoted fields
(double quotes) are honoured.  Ties are broken by the fixed order of
:data:`DELIMITERS`.  Invalid input raises ``TypeError`` or ``ValueError``.
"""

import csv
from dataclasses import dataclass
from typing import List, Optional, Sequence

DELIMITERS: str = ",\t;|"


@dataclass(frozen=True)
class Dialect:
    """Result of sniffing: delimiter, header presence, column count."""

    delimiter: str
    has_header: bool
    columns: int


def _check_sample(sample: str) -> None:
    if not isinstance(sample, str):
        raise TypeError("sample must be a str")
    if not sample.strip():
        raise ValueError("sample is empty")


def _check_delimiters(delimiters: str) -> str:
    if not isinstance(delimiters, str):
        raise TypeError("delimiters must be a str")
    if not delimiters:
        raise ValueError("delimiters must not be empty")
    for ch in delimiters:
        if ch not in DELIMITERS:
            raise ValueError(f"unsupported delimiter: {ch!r}")
    if len(set(delimiters)) != len(delimiters):
        raise ValueError("delimiters contain duplicates")
    return delimiters


def _check_max_rows(max_rows: int) -> None:
    if isinstance(max_rows, bool) or not isinstance(max_rows, int):
        raise TypeError("max_rows must be an int")
    if max_rows < 1:
        raise ValueError("max_rows must be >= 1")


def _parse(sample: str, delimiter: str, max_rows: int) -> List[List[str]]:
    lines = sample.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    rows: List[List[str]] = []
    try:
        for row in csv.reader(lines, delimiter=delimiter, quotechar='"'):
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            rows.append(row)
            if len(rows) >= max_rows:
                break
    except csv.Error as exc:
        raise ValueError(f"malformed sample: {exc}") from exc
    return rows


def sniff_delimiter(
    sample: str, delimiters: str = DELIMITERS, max_rows: int = 100
) -> str:
    """Return the most plausible delimiter; raise ValueError if none fits."""
    _check_sample(sample)
    cands = _check_delimiters(delimiters)
    _check_max_rows(max_rows)
    best: Optional[tuple] = None
    best_delim = ""
    for index, delim in enumerate(cands):
        try:
            rows = _parse(sample, delim, max_rows)
        except ValueError:
            continue
        if not rows:
            continue
        counts = [len(r) for r in rows]
        modal = max(sorted(set(counts)), key=lambda c: (counts.count(c), c))
        if modal < 2:
            continue
        agree = counts.count(modal)
        key = (agree / len(rows), agree, modal, -index)
        if best is None or key > best:
            best, best_delim = key, delim
    if best is None:
        raise ValueError("no delimiter detected")
    return best_delim


def _is_number(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    try:
        number = float(text)
    except ValueError:
        return False
    return number == number and number not in (float("inf"), float("-inf"))


def sniff_header(sample: str, delimiter: str, max_rows: int = 100) -> bool:
    """Return True if the first row looks like a header.

    Needs at least two rows; the first row votes as a header when a column
    is numeric in the body but its first cell is not, and against when the
    first cell is numeric too.  Purely textual samples return False.
    """
    _check_sample(sample)
    if not isinstance(delimiter, str):
        raise TypeError("delimiter must be a str")
    if delimiter not in tuple(DELIMITERS):
        raise ValueError(f"unsupported delimiter: {delimiter!r}")
    _check_max_rows(max_rows)
    rows = _parse(sample, delimiter, max_rows)
    if len(rows) < 2:
        return False
    head, body = rows[0], [r for r in rows[1:] if len(r) == len(rows[0])]
    if not body:
        return False
    votes = 0
    for col, cell in enumerate(head):
        values = [r[col] for r in body if r[col].strip()]
        if not values or not all(_is_number(v) for v in values):
            continue
        votes += -1 if _is_number(cell) else 1
    return votes > 0


def sniff(
    sample: str, delimiters: Sequence[str] = tuple(DELIMITERS), max_rows: int = 100
) -> Dialect:
    """Detect delimiter and header presence for ``sample``."""
    if isinstance(delimiters, str):
        joined = delimiters
    else:
        joined = "".join(delimiters)
    delim = sniff_delimiter(sample, joined, max_rows)
    rows = _parse(sample, delim, max_rows)
    return Dialect(delim, sniff_header(sample, delim, max_rows), len(rows[0]))
