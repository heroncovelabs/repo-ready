"""Deterministic delimiter and header sniffing for tabular text samples."""

from __future__ import annotations

import csv
import io
from collections import Counter
from dataclasses import dataclass

CANDIDATE_DELIMITERS: tuple[str, ...] = (",", "\t", ";", "|")


@dataclass(frozen=True)
class DialectResult:
    delimiter: str
    has_header: bool
    columns: int
    rows: int


def _parse(sample: str, delimiter: str) -> list[list[str]]:
    reader = csv.reader(io.StringIO(sample, newline=""), delimiter=delimiter)
    try:
        return [row for row in reader if row]
    except csv.Error:
        return []


def _is_number(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    try:
        float(text)
    except ValueError:
        return False
    return text.lower() not in {"nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"}


def detect_delimiter(sample: str) -> str:
    """Return the most plausible delimiter; raise ValueError if none fits."""
    if not isinstance(sample, str):
        raise TypeError("sample must be a str")
    if not sample.strip():
        raise ValueError("sample must not be empty")
    best: tuple[float, int, int] | None = None
    best_delim = ""
    for index, delim in enumerate(CANDIDATE_DELIMITERS):
        rows = _parse(sample, delim)
        if not rows:
            continue
        mode, freq = _mode(rows)
        if mode < 2:
            continue
        key = (freq / len(rows), mode, -index)
        if best is None or key > best:
            best = key
            best_delim = delim
    if best is None:
        raise ValueError("no supported delimiter detected")
    return best_delim


def _mode(rows: list[list[str]]) -> tuple[int, int]:
    counts = Counter(len(r) for r in rows)
    # highest frequency, then larger column count (deterministic)
    mode = max(counts, key=lambda n: (counts[n], n))
    return mode, counts[mode]


def detect_header(sample: str, delimiter: str) -> bool:
    """Return True if the first row looks like a header row."""
    if not isinstance(sample, str):
        raise TypeError("sample must be a str")
    if delimiter not in CANDIDATE_DELIMITERS:
        raise ValueError(f"unsupported delimiter: {delimiter!r}")
    rows = _parse(sample, delimiter)
    if len(rows) < 2:
        return False
    first, rest = rows[0], rows[1:]
    width = len(first)
    if width < 2:
        return False
    cells = [c.strip() for c in first]
    if any(not c for c in cells) or any(_is_number(c) for c in cells):
        return False
    if len({c.lower() for c in cells}) != width:
        return False
    data = [r for r in rest if len(r) == width]
    if not data:
        return False
    for col in range(width):
        values = [r[col] for r in data if r[col].strip()]
        if values and all(_is_number(v) for v in values):
            return True
    return False


def sniff(sample: str) -> DialectResult:
    """Detect delimiter and header presence for ``sample``."""
    delimiter = detect_delimiter(sample)
    rows = _parse(sample, delimiter)
    columns, _ = _mode(rows)
    return DialectResult(
        delimiter=delimiter,
        has_header=detect_header(sample, delimiter),
        columns=columns,
        rows=len(rows),
    )
