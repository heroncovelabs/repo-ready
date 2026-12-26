"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a JSON-serializable report:

* a dialect (delimiter chosen deterministically from a fixed candidate list
  unless given explicitly),
* one entry per column in header order with its inferred type
  (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null count and
  rate, distinct count, and min/max bounds,
* anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each with an exact 1-based physical line number.

Column type rule: the most common type among the non-null cells wins, with
``int`` counted as ``float`` once the column holds any ``float``.  Ties are
broken by the fixed order in :data:`KIND_ORDER`.  Every other non-null cell is
type drift, regardless of how many rows the column has.

Only the standard library is used.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = [
    "CANDIDATE_DELIMITERS",
    "DEFAULT_NULL_THRESHOLD",
    "KIND_ORDER",
    "classify_value",
    "profile_csv",
]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
DEFAULT_NULL_THRESHOLD = 0.5
# Tie-break order for column type selection (earlier wins on equal counts).
KIND_ORDER = ("float", "int", "iso_date", "bool", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def classify_value(value: str) -> str:
    """Return the kind of one stripped, non-null cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        if math.isfinite(float(value)):
            return "float"
        return "string"
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _parse(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if not row:
            continue
        records.append((start, row))
    return records


def _choose_delimiter(text: str) -> str:
    best = ","
    best_score = (0, 0)
    for candidate in CANDIDATE_DELIMITERS:
        try:
            records = _parse(text, candidate)
        except csv.Error:
            continue
        widths = Counter(len(cells) for _, cells in records if len(cells) > 1)
        if not widths:
            continue
        # Most common width among multi-column rows; ties prefer the wider one.
        width, count = max(widths.items(), key=lambda item: (item[1], item[0]))
        score = (count, width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _kind_for_column(counts: Counter[str]) -> str:
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    present = [kind for kind in KIND_ORDER if counts.get(kind)]
    if not present:
        return "string"
    return max(present, key=lambda kind: (counts[kind], -KIND_ORDER.index(kind)))


def _is_drift(cell_kind: str, column_kind: str) -> bool:
    if cell_kind == column_kind:
        return False
    return not (column_kind == "float" and cell_kind == "int")


def _bounds(column_kind: str, values: list[str]) -> tuple[Any, Any]:
    if not values or column_kind == "bool":
        return None, None
    if column_kind == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if column_kind == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic report dictionary.

    Blank lines are ignored.  The first non-blank record is the header.  Cells
    missing from a short row count as null; extra cells in a long row are not
    profiled.  A column is ``high_null`` when its null rate is strictly greater
    than ``null_threshold``.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is not None and len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    if text.startswith("\ufeff"):
        text = text[1:]
    chosen = delimiter if delimiter is not None else _choose_delimiter(text)
    dialect = {"delimiter": chosen, "quotechar": '"', "doublequote": True}

    try:
        records = _parse(text, chosen)
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc

    if not records:
        return {
            "dialect": dialect,
            "header": [],
            "row_count": 0,
            "columns": [],
            "duplicate_headers": [],
            "ragged_rows": [],
            "type_drift": [],
            "high_null_columns": [],
        }

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    data = records[1:]
    width = len(header)
    row_count = len(data)

    # Duplicate headers.
    positions_by_name: dict[str, list[int]] = {}
    for pos, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(pos)
    duplicate_headers = [
        {"name": name, "positions": positions, "line": header_line}
        for name, positions in positions_by_name.items()
        if len(positions) > 1
    ]
    duplicate_headers.sort(key=lambda item: item["positions"][0])

    # Ragged rows.
    ragged_rows = [
        {"line": line, "expected": width, "actual": len(cells)}
        for line, cells in data
        if len(cells) != width
    ]

    # Per-cell kinds.
    column_cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    for line, cells in data:
        for idx in range(width):
            raw = cells[idx] if idx < len(cells) else ""
            column_cells[idx].append((line, raw.strip()))

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null_columns: list[str] = []
    for idx, name in enumerate(header):
        cells = column_cells[idx]
        non_null = [(line, value) for line, value in cells if value != ""]
        kinds = [(line, value, classify_value(value)) for line, value in non_null]
        counts: Counter[str] = Counter(kind for _, _, kind in kinds)
        column_kind = _kind_for_column(counts)

        conforming: list[str] = []
        drift_count = 0
        for line, value, kind in kinds:
            if _is_drift(kind, column_kind):
                drift_count += 1
                type_drift.append(
                    {
                        "line": line,
                        "position": idx + 1,
                        "name": name,
                        "value": value,
                        "expected_type": column_kind,
                        "actual_type": kind,
                    }
                )
            else:
                conforming.append(value)

        null_count = len(cells) - len(non_null)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        high_null = null_rate > null_threshold
        if high_null:
            high_null_columns.append(name)
        minimum, maximum = _bounds(column_kind, conforming)
        columns.append(
            {
                "position": idx + 1,
                "name": name,
                "type": column_kind,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in non_null}),
                "min": minimum,
                "max": maximum,
                "drift_count": drift_count,
                "high_null": high_null,
            }
        )

    type_drift.sort(key=lambda item: (item["line"], item["position"]))
    return {
        "dialect": dialect,
        "header": header,
        "row_count": row_count,
        "columns": columns,
        "duplicate_headers": duplicate_headers,
        "ragged_rows": ragged_rows,
        "type_drift": type_drift,
        "high_null_columns": high_null_columns,
    }
