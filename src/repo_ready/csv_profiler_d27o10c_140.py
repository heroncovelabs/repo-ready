"""Profile CSV text: infer column types and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module only and
returns a JSON-serializable report:

* ``columns``: one entry per header column, in header order, with ``index``,
  ``name``, ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  ``null_count``, ``null_rate``, ``distinct_count``, ``min`` and ``max``.
* ``row_count``: number of well-formed data rows (blank lines are ignored).
* ``issues``: anomalies, each with a 1-based physical ``line`` where applicable:

  - ``duplicate_header``: a header name occurs more than once (``indices`` are
    0-based column positions).
  - ``ragged_row``: a row whose cell count differs from the header.
  - ``type_drift``: a non-null cell whose kind differs from the dominant kind
    of its column (ints are compatible with floats).
  - ``high_null``: a column whose null rate exceeds ``null_threshold``.

Null cells are empty or one of :data:`NULL_TOKENS` (case-insensitive, after
stripping whitespace). Ragged rows are reported but excluded from column
statistics. Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["DEFAULT_NULL_THRESHOLD", "NULL_TOKENS", "profile_csv"]

DEFAULT_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "na", "n/a", "nan", "none"})

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_TOKENS = frozenset({"true", "false"})
_KIND_PRIORITY = ("int", "float", "bool", "iso_date", "string")


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(kind, parsed)`` for a non-null, stripped cell value."""
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
    lowered = value.lower()
    if lowered in _BOOL_TOKENS:
        return "bool", lowered == "true"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return "iso_date", value
    return "string", value


def _column_type(kinds: set[str]) -> str:
    if not kinds:
        return "string"
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds <= {"int", "float"}:
        return "float"
    return "string"


def _compatible(expected: str, actual: str) -> bool:
    return expected == actual or {expected, actual} <= {"int", "float"}


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, row)`` for every CSV record, 1-based lines."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    line = 1
    while True:
        try:
            row = next(reader)
        except StopIteration:
            return records
        except csv.Error as exc:
            raise ValueError(f"line {line}: {exc}") from exc
        records.append((line, row))
        line = reader.line_num + 1


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header. Raises ``TypeError`` if ``text``
    is not a string, ``ValueError`` for an invalid ``delimiter`` or
    ``null_threshold`` (must be within ``[0, 1]``) or malformed CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if (
        isinstance(null_threshold, bool)
        or not isinstance(null_threshold, (int, float))
        or not 0 <= null_threshold <= 1
    ):
        raise ValueError("null_threshold must be a number between 0 and 1")

    records = [(line, row) for line, row in _read_records(text, delimiter) if row]
    if not records:
        return {"columns": [], "row_count": 0, "issues": []}

    header_line, raw_header = records[0]
    names = [cell.strip() for cell in raw_header]
    width = len(names)

    positions: dict[str, list[int]] = {}
    for idx, name in enumerate(names):
        positions.setdefault(name, []).append(idx)
    issues: list[dict[str, Any]] = [
        {"type": "duplicate_header", "line": header_line, "column": name, "indices": idxs}
        for name, idxs in positions.items()
        if len(idxs) > 1
    ]

    # Row-level issues are (line, column_index, issue) and sorted before output.
    row_issues: list[tuple[int, int, dict[str, Any]]] = []
    columns: list[list[tuple[int, str]]] = [[] for _ in names]
    row_count = 0
    for line, row in records[1:]:
        if len(row) != width:
            row_issues.append(
                (line, -1, {"type": "ragged_row", "line": line, "expected": width, "actual": len(row)})
            )
            continue
        row_count += 1
        for idx, cell in enumerate(row):
            columns[idx].append((line, cell.strip()))

    profiles: list[dict[str, Any]] = []
    tail_issues: list[dict[str, Any]] = []
    for idx, name in enumerate(names):
        entries = columns[idx]
        present = [(line, value) for line, value in entries if value.lower() not in NULL_TOKENS]
        classified = [(line, value, *_classify(value)) for line, value in present]
        kinds = Counter(kind for _, _, kind, _ in classified)
        ctype = _column_type(set(kinds))

        if kinds:
            dominant = max(kinds, key=lambda k: (kinds[k], -_KIND_PRIORITY.index(k)))
            for line, value, kind, _ in classified:
                if not _compatible(dominant, kind):
                    row_issues.append(
                        (
                            line,
                            idx,
                            {
                                "type": "type_drift",
                                "line": line,
                                "column": name,
                                "expected": dominant,
                                "actual": kind,
                                "value": value,
                            },
                        )
                    )

        if ctype in ("int", "float"):
            bounds: list[Any] = [parsed for _, _, _, parsed in classified]
        elif ctype == "bool":
            bounds = []
        else:
            bounds = [value for _, value in present]
        null_count = len(entries) - len(present)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        profile = {
            "index": idx,
            "name": name,
            "type": ctype,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value in present}),
            "min": min(bounds) if bounds else None,
            "max": max(bounds) if bounds else None,
        }
        profiles.append(profile)
        if row_count and null_rate > null_threshold:
            tail_issues.append({"type": "high_null", "column": name, "null_rate": null_rate})

    row_issues.sort(key=lambda item: (item[0], item[1]))
    issues.extend(issue for _, _, issue in row_issues)
    issues.extend(tail_issues)
    return {"columns": profiles, "row_count": row_count, "issues": issues}
