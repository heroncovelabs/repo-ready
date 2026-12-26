"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a JSON-serializable report with:

- ``dialect``: the delimiter chosen from ``, ; \\t |`` (ties go to the
  earliest candidate, so single-column input defaults to ``,``) and the quote
  character ``"``;
- ``columns``: one entry per header column, in header order, with an inferred
  type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null count
  and rate, distinct non-null count, min/max bounds and drift count;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each with its exact 1-based physical line number where the
  anomaly is tied to a line, sorted by line, type and column.

Only the standard library ``csv`` module is used.  Cell values are stripped of
surrounding whitespace before classification; an empty cell is null.

Type inference
--------------
Every non-null cell is classified on its own.  The column type is the most
common cell type; ``int`` cells count as ``float`` once the column holds at
least one ``float`` cell.  Ties are broken by the earlier first occurrence in
the column.  Every other non-null cell is *type drift* and is reported with
its line, regardless of how short the column is.  Columns without any non-null
cell are reported as ``string``.

Ragged rows
-----------
A data row whose field count differs from the header is reported as a
``ragged_row`` anomaly.  Fields missing from a short row count as null cells;
fields beyond the header width are ignored for profiling.  Blank lines are not
records and are skipped.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import re
from typing import Any

__all__ = ["profile_csv", "DELIMITER_CANDIDATES", "DEFAULT_HIGH_NULL_THRESHOLD"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = frozenset({"true", "false"})
_BOM = "\ufeff"
_MAX_VALUE_CHARS = 200


def _classify(value: str) -> str:
    """Return the cell type of a stripped, non-empty value."""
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


def _read_records(text: str, delim: str) -> list[tuple[int, list[str]]]:
    """Parse ``text`` into ``(start_line, fields)`` pairs, skipping blank lines."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    records: list[tuple[int, list[str]]] = []
    while True:
        before = reader.line_num
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"malformed CSV near line {before + 1}: {exc}") from exc
        if row:
            records.append((before + 1, row))
    return records


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most consistent field counts."""
    best_delim = DELIMITER_CANDIDATES[0]
    best_score: tuple[int, int] | None = None
    for delim in DELIMITER_CANDIDATES:
        try:
            records = _read_records(text, delim)
        except ValueError:
            continue
        if not records:
            continue
        width = len(records[0][1])
        consistent = sum(1 for _, row in records if len(row) == width)
        score = (consistent if width > 1 else 0, width)
        if best_score is None or score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def _json_value(value: str) -> str:
    """Truncate very long cell values so anomaly reports stay small."""
    if len(value) > _MAX_VALUE_CHARS:
        return value[:_MAX_VALUE_CHARS] + "..."
    return value


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    A column is reported as ``high_null`` when its null rate is at least
    ``high_null_threshold`` (and it has at least one data row).
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    if text.startswith(_BOM):
        text = text[len(_BOM):]

    delim = _sniff_delimiter(text)
    records = _read_records(text, delim)
    dialect = {"delimiter": delim, "quotechar": '"'}

    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, raw_header = records[0]
    names = [name.strip() for name in raw_header]
    width = len(names)
    data = records[1:]

    anomalies: list[dict[str, Any]] = []

    # Duplicate header names.
    by_name: dict[str, list[int]] = {}
    for idx, name in enumerate(names):
        by_name.setdefault(name, []).append(idx)
    for name, indices in by_name.items():
        if len(indices) > 1:
            anomalies.append(
                {
                    "type": "duplicate_header",
                    "line": header_line,
                    "name": name,
                    "columns": indices,
                }
            )

    # Per-column cell collection.
    # cells[idx] = list of (line, stripped value) for every data row, None for
    # null cells (including fields missing from short rows).
    cells: list[list[tuple[int, str | None]]] = [[] for _ in range(width)]
    for line, row in data:
        if len(row) != width:
            anomalies.append(
                {
                    "type": "ragged_row",
                    "line": line,
                    "expected_fields": width,
                    "actual_fields": len(row),
                }
            )
        for idx in range(width):
            if idx < len(row):
                value = row[idx].strip()
                cells[idx].append((line, value if value else None))
            else:
                cells[idx].append((line, None))

    row_count = len(data)
    columns: list[dict[str, Any]] = []

    for idx, name in enumerate(names):
        column_cells = cells[idx]
        non_null = [(line, value) for line, value in column_cells if value is not None]
        null_count = row_count - len(non_null)
        null_rate = (null_count / row_count) if row_count else 0.0

        classified = [(line, value, _classify(value)) for line, value in non_null]
        counts: dict[str, int] = {}
        first_seen: dict[str, int] = {}
        for pos, (_, _, ctype) in enumerate(classified):
            counts[ctype] = counts.get(ctype, 0) + 1
            first_seen.setdefault(ctype, pos)

        # int counts as float once the column holds a float.
        if "float" in counts and "int" in counts:
            counts["float"] += counts.pop("int")
            first_seen["float"] = min(
                first_seen["float"], first_seen.pop("int")
            )

        if counts:
            column_type = min(
                counts,
                key=lambda t: (-counts[t], first_seen[t]),
            )
        else:
            column_type = "string"

        def conforms(ctype: str) -> bool:
            if column_type == "float":
                return ctype in ("int", "float")
            return ctype == column_type

        conforming_values: list[str] = []
        drift_count = 0
        for line, value, ctype in classified:
            if conforms(ctype):
                conforming_values.append(value)
            else:
                drift_count += 1
                anomalies.append(
                    {
                        "type": "type_drift",
                        "line": line,
                        "column": name,
                        "column_index": idx,
                        "value": _json_value(value),
                        "expected_type": column_type,
                        "observed_type": ctype,
                    }
                )

        min_value: Any = None
        max_value: Any = None
        if conforming_values:
            if column_type == "float":
                numbers = [float(v) for v in conforming_values]
                min_value, max_value = min(numbers), max(numbers)
            elif column_type == "int":
                numbers_i = [int(v) for v in conforming_values]
                min_value, max_value = min(numbers_i), max(numbers_i)
            elif column_type == "iso_date":
                min_value, max_value = min(conforming_values), max(conforming_values)
            elif column_type == "string":
                min_value, max_value = min(conforming_values), max(conforming_values)
            # bool columns have no meaningful bounds.

        if row_count and null_rate >= high_null_threshold:
            anomalies.append(
                {
                    "type": "high_null",
                    "column": name,
                    "column_index": idx,
                    "null_count": null_count,
                    "null_rate": round(null_rate, 6),
                }
            )

        columns.append(
            {
                "index": idx,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": round(null_rate, 6),
                "distinct_count": len({value for _, value in non_null}),
                "min": min_value,
                "max": max_value,
                "drift_count": drift_count,
            }
        )

    anomalies.sort(
        key=lambda a: (
            a.get("line", 0),
            a["type"],
            a.get("column_index", -1),
            a.get("name", ""),
        )
    )

    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
