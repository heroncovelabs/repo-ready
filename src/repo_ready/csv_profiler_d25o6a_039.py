"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a plain :class:`dict` (directly
JSON-serializable) describing:

- the delimiter used (detected from a fixed candidate list when not given);
- per column, in header order: the inferred type (``int``, ``float``,
  ``bool``, ``iso_date`` or ``string``), null count and rate, distinct
  non-null value count and min/max bounds of the conforming values;
- anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each with the exact 1-based physical line number.

Only the standard library ``csv`` module is used for parsing.

Type inference
--------------
Each non-null cell (whitespace-stripped; empty or whitespace-only cells are
nulls) is classified on its own.  The column type is the most common cell
type, except that an ``int`` cell counts as ``float`` once the column holds at
least one ``float`` cell.  Ties are resolved in the fixed order
``string > float > int > iso_date > bool`` (the more general type wins).
Every non-null cell whose type differs from the column type is *type drift*
and is reported with its line.  There is no minimum sample size or minimum
share: a column with a single odd cell is already reported.

Records
-------
Blank physical lines are skipped.  The first remaining record is the header.
A record whose field count differs from the header is *ragged*; missing
trailing cells are treated as nulls and surplus cells are ignored for
profiling, but the row is reported.  Line numbers refer to the physical line
on which each record starts.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import re
from typing import Any

__all__ = ["profile_csv", "DEFAULT_DELIMITERS", "DEFAULT_NULL_THRESHOLD"]

DEFAULT_DELIMITERS = (",", ";", "\t", "|")
DEFAULT_NULL_THRESHOLD = 0.5

# Priority used to break ties between equally common cell types.
_TIE_ORDER = ("string", "float", "int", "iso_date", "bool")

_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")


def _classify(value: str) -> str:
    """Return the type name of one stripped, non-empty cell."""
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if _DATE_RE.match(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    if value.lower() in ("true", "false"):
        return "bool"
    return "string"


def _numeric(value: str, column_type: str) -> int | float:
    return float(value) if column_type == "float" else int(value)


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the widest consistent header.

    Each candidate is scored by the header width and by how many records share
    that width; ties keep the order of :data:`DEFAULT_DELIMITERS`.
    """
    best = DEFAULT_DELIMITERS[0]
    best_score: tuple[int, int] = (-1, -1)
    for candidate in DEFAULT_DELIMITERS:
        try:
            rows = _parse_with(text, candidate)
        except csv.Error:
            continue
        if not rows:
            continue
        width = len(rows[0][1])
        if width < 2:
            continue
        consistent = sum(1 for _, fields in rows if len(fields) == width)
        score = (consistent, width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _parse_with(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    if text.startswith("\ufeff"):
        text = text[1:]
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    last_line = 0
    for fields in reader:
        start = last_line + 1
        last_line = reader.line_num
        if not fields or (len(fields) == 1 and not fields[0].strip()):
            continue  # blank physical line
        records.append((start, fields))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect detection.  Columns with a null rate of at
    least ``null_threshold`` are reported as high-null.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")

    chosen = delimiter if delimiter is not None else _detect_delimiter(text)
    if len(chosen) != 1:
        raise ValueError("delimiter must be a single character")
    records = _parse_with(text, chosen)

    report: dict[str, Any] = {
        "dialect": {"delimiter": chosen},
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, header = records[0]
    data = records[1:]
    width = len(header)
    report["row_count"] = len(data)
    anomalies = report["anomalies"]

    # Duplicate header names, reported in first-appearance order.
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "indices": indices, "line": header_line}
            )

    # Ragged rows.
    for line, fields in data:
        if len(fields) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(fields)}
            )

    row_count = len(data)
    for index, name in enumerate(header):
        cells: list[tuple[int, str]] = []  # (line, stripped value) for non-null cells
        nulls = 0
        for line, fields in data:
            raw = fields[index] if index < len(fields) else ""
            value = raw.strip()
            if value:
                cells.append((line, value))
            else:
                nulls += 1

        typed = [(line, value, _classify(value)) for line, value in cells]
        counts: dict[str, int] = {}
        for _, _, kind in typed:
            counts[kind] = counts.get(kind, 0) + 1
        if counts.get("float"):
            # int counts as float once the column holds a float.
            counts["float"] += counts.pop("int", 0)

        if counts:
            column_type = max(
                counts,
                key=lambda k: (counts[k], -_TIE_ORDER.index(k)),
            )
        else:
            column_type = "string"

        def conforms(kind: str) -> bool:
            if kind == column_type:
                return True
            return column_type == "float" and kind == "int"

        conforming: list[tuple[str, str]] = []
        for line, value, kind in typed:
            if conforms(kind):
                conforming.append((value, kind))
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected_type": column_type,
                        "observed_type": kind,
                    }
                )

        minimum: Any = None
        maximum: Any = None
        if column_type in ("int", "float"):
            numbers = [_numeric(v, column_type) for v, _ in conforming]
            if numbers:
                minimum, maximum = min(numbers), max(numbers)
        elif column_type in ("iso_date", "string") and conforming:
            values = [v for v, _ in conforming]
            minimum, maximum = min(values), max(values)

        null_rate = round(nulls / row_count, 6) if row_count else 0.0
        column = {
            "index": index,
            "name": name,
            "type": column_type,
            "null_count": nulls,
            "null_rate": null_rate,
            "distinct_count": len({v for _, v in cells}),
            "min": minimum,
            "max": maximum,
        }
        report["columns"].append(column)

        if row_count and null_rate >= null_threshold:
            anomalies["high_null_columns"].append(
                {"name": name, "index": index, "null_rate": null_rate}
            )

    return report
