"""Deterministic delimiter and header detection for tabular text samples."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass

CANDIDATE_DELIMITERS: tuple[str, ...] = (",", "\t", ";", "|")


@dataclass(frozen=True)
class SniffResult:
    delimiter: str
    has_header: bool


def _parse(lines: list[str], delimiter: str) -> list[list[str]]:
    try:
        return list(csv.reader(lines, delimiter=delimiter, strict=False))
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
    return True


def _score(rows: list[list[str]]) -> tuple[int, int]:
    """Return (consistent_row_count, width) for the most common width > 1."""
    widths = Counter(len(r) for r in rows if len(r) > 1)
    if not widths:
        return (0, 0)
    width, count = sorted(widths.items(), key=lambda kv: (-kv[1], -kv[0]))[0]
    return (count, width)


def _lines(sample: str) -> list[str]:
    if not isinstance(sample, str):
        raise TypeError("sample must be a str")
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("sample is empty")
    return lines


def detect_delimiter(sample: str) -> str:
    """Detect the delimiter; raise ValueError if none is evident."""
    lines = _lines(sample)
    best: str | None = None
    best_score = (0, 0)
    for delim in CANDIDATE_DELIMITERS:  # earlier candidates win ties
        score = _score(_parse(lines, delim))
        if score > best_score:
            best, best_score = delim, score
    if best is None:
        raise ValueError("no delimiter detected")
    return best


def detect_header(sample: str, delimiter: str) -> bool:
    """Heuristically decide whether the first row is a header."""
    if not isinstance(delimiter, str) or delimiter not in CANDIDATE_DELIMITERS:
        raise ValueError(f"unsupported delimiter: {delimiter!r}")
    lines = _lines(sample)
    rows = _parse(lines, delimiter)
    if not rows:
        raise ValueError("sample could not be parsed")
    width = len(rows[0])
    data = [r for r in rows[1:] if len(r) == width]
    if not data:
        return False
    head = [c.strip() for c in rows[0]]
    if all(_is_number(c) for c in head):
        return False
    votes = 0
    for i, cell in enumerate(head):
        column = [r[i] for r in data]
        if all(_is_number(v) for v in column):
            votes += -1 if _is_number(cell) else 1
    if votes != 0:
        return votes > 0
    return all(head) and len(set(head)) == len(head) and not any(
        _is_number(c) for c in head
    )


def sniff(sample: str) -> SniffResult:
    """Detect delimiter and header presence for a text sample."""
    delimiter = detect_delimiter(sample)
    return SniffResult(delimiter, detect_header(sample, delimiter))
