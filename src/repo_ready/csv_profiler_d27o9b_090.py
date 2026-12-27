"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the standard :mod:`csv` module only and
returns a plain :class:`dict` (JSON-serializable) describing:

- the detected dialect (field delimiter);
- per-column inferred type (``int``, ``float``, ``bool``, ``iso_date``,
  ``string``; ``None`` when a column holds no non-null cell), null rate,
  distinct count and min/max bounds, in header order;
- anomalies with exact 1-based physical line numbers: ragged rows, duplicate
  header names, high-null columns and type-drift cells.

Typing rules:

- A cell is null when it is empty after stripping whitespace.  Null cells
  are never typed and never count as drift.
- Each non-null cell gets one raw type.  The column's dominant type is the
  most common raw type; ties are broken by the order
  ``int, float, bool, iso_date, string``.
- Once a column holds at least one float, its int cells count as float.
- Every non-null cell whose effective type differs from the dominant type is
  type drift, however short the column is.

Ragged rows (a field count different from the header's) are reported.  Their
missing trailing cells count as nulls; extra cells are ignored for column
statistics.  Blank lines are skipped and are not data rows.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import re
from typing import Any

__all__ = ["profile_csv", "DELIMITER_CANDIDATES", "TYPE_PRIORITY"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
TYPE_PRIORITY = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = frozenset({"true", "false"})


def _detect_delimiter(text: str) -> str:
    """Pick the candidate that splits the first non-blank line into most fields."""
    first = ""
    for line in text.splitlines():
        if line.strip():
            first = line
            break
    best, best_count = ",", 1
    for candidate in DELIMITER_CANDIDATES:
        count = len(next(csv.reader([first], delimiter=candidate)))
        if count > best_count:
            best, best_count = candidate, count
    return best


def _raw_type(value: str) -> str:
    """Return the raw type of a stripped, non-empty cell."""
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _DATE_RE.match(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _effective_type(raw: str, column_has_float: bool) -> str:
    if raw == "int" and column_has_float:
        return "float"
    return raw


def _dominant(counts: dict[str, int]) -> str | None:
    best: str | None = None
    best_count = 0
    for name in TYPE_PRIORITY:
        count = counts.get(name, 0)
        if count > best_count:
            best, best_count = name, count
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    try:
        while True:
            start = reader.line_num + 1
            try:
                fields = next(reader)
            except StopIteration:
                break
            if fields:
                records.append((start, fields))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {reader.line_num + 1}: {exc}") from exc
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect detection.  A column is reported under
    ``issues.high_null_columns`` when its null rate is at least
    ``null_threshold``.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)

    records = _read_records(text, delimiter)
    if not records:
        return {
            "dialect": {"delimiter": delimiter},
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "issues": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    _, header = records[0]
    data = records[1:]
    width = len(header)

    # Ragged rows and per-column cell lists (missing trailing cells -> "").
    ragged_rows: list[dict[str, int]] = []
    cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    for line, fields in data:
        if len(fields) != width:
            ragged_rows.append(
                {"line": line, "expected": width, "actual": len(fields)}
            )
        for index in range(width):
            value = fields[index].strip() if index < len(fields) else ""
            cells[index].append((line, value))

    # Duplicate header names, in header order of first occurrence.
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    row_count = len(data)
    columns: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []

    for index, name in enumerate(header):
        column_cells = cells[index]
        non_null = [(line, value) for line, value in column_cells if value]
        raw_counts: dict[str, int] = {}
        raws: list[tuple[int, str, str]] = []
        for line, value in non_null:
            raw = _raw_type(value)
            raws.append((line, value, raw))
            raw_counts[raw] = raw_counts.get(raw, 0) + 1
        has_float = raw_counts.get("float", 0) > 0
        effective_counts: dict[str, int] = {}
        for _, _, raw in raws:
            eff = _effective_type(raw, has_float)
            effective_counts[eff] = effective_counts.get(eff, 0) + 1
        dominant = _dominant(effective_counts)

        matching: list[str] = []
        for line, value, raw in raws:
            eff = _effective_type(raw, has_float)
            if eff == dominant:
                matching.append(value)
            else:
                drift.append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected_type": dominant,
                        "actual_type": eff,
                    }
                )

        minimum: Any = None
        maximum: Any = None
        if matching and dominant in ("int", "float"):
            convert = float if dominant == "float" else int
            numbers = [convert(v) for v in matching]
            minimum, maximum = min(numbers), max(numbers)
        elif matching and dominant in ("iso_date", "string"):
            # ISO dates sort chronologically as strings; strings lexicographically.
            minimum, maximum = min(matching), max(matching)

        null_count = row_count - len(non_null)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "inferred_type": dominant,
                "row_count": row_count,
                "non_null_count": len(non_null),
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in non_null}),
                "min": minimum,
                "max": maximum,
            }
        )
        if row_count and null_rate >= null_threshold:
            high_null.append({"name": name, "index": index, "null_rate": null_rate})

    return {
        "dialect": {"delimiter": delimiter},
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "issues": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
