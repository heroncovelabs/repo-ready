"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and uses only the standard library ``csv``
module.  It returns a JSON-serializable mapping with:

* ``dialect`` - the delimiter and quote character used for parsing;
* ``row_count`` / ``column_count`` - data rows (blank lines excluded) and
  header width;
* ``columns`` - one entry per header column, in header order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null counts and rates, distinct counts and min/max bounds;
* ``anomalies`` - ragged rows, duplicate header names, high-null columns and
  type-drift cells, with exact 1-based physical line numbers.

Column typing: each non-null cell is classified on its own.  The column type is
the most common kind among its non-null cells; ``int`` cells count as ``float``
once the column holds a float.  Ties go to the more general type (string, then
float, iso_date, int, bool).  Every other non-null cell is type drift and is
reported, regardless of column length.  Empty or whitespace-only cells are
nulls.  A column with no non-null cells is typed ``string``.

Ragged rows are reported with their actual cell count; missing trailing cells
count as nulls and extra cells are ignored.  Output is a pure function of the
input text.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
DEFAULT_DELIMITER = ","
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 8192

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = frozenset({"true", "false"})

# Tie-break precedence: higher wins when two kinds have the same count.
_GENERALITY = {"string": 5, "float": 4, "iso_date": 3, "int": 2, "bool": 1}


def _classify(text: str) -> tuple[str, Any]:
    """Return ``(kind, parsed)`` for a stripped, non-empty cell."""
    if _INT_RE.match(text):
        return "int", int(text)
    if _FLOAT_RE.match(text):
        return "float", float(text)
    lowered = text.lower()
    if lowered in _BOOL_VALUES:
        return "bool", lowered == "true"
    if _DATE_RE.match(text):
        try:
            return "iso_date", _dt.date.fromisoformat(text).isoformat()
        except ValueError:
            pass
    return "string", text


def _sniff_dialect(text: str, delimiter: str | None) -> dict[str, str]:
    if delimiter is None:
        try:
            sniffed = csv.Sniffer().sniff(
                text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS
            )
            delimiter = sniffed.delimiter
        except csv.Error:
            delimiter = DEFAULT_DELIMITER
    return {"delimiter": delimiter, "quotechar": '"'}


def _iter_records(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    out: list[tuple[int, list[str]]] = []
    previous_end = 0
    try:
        for row in reader:
            end = reader.line_num
            start = previous_end + 1
            previous_end = end
            if row:
                out.append((start, row))
    except csv.Error as exc:
        raise ValueError(
            f"malformed CSV near line {previous_end + 1}: {exc}"
        ) from None
    return out


def _winner(counts: Counter) -> str:
    if not counts:
        return "string"
    return max(counts, key=lambda kind: (counts[kind], _GENERALITY[kind]))


def _conforms(kind: str, winner: str) -> bool:
    return kind == winner or (winner == "float" and kind == "int")


def _bounds(winner: str, conforming: list[tuple[str, Any]]) -> tuple[Any, Any]:
    if winner == "bool" or not conforming:
        return None, None
    values = [parsed for _, parsed in conforming]
    if winner == "int":
        return min(values), max(values)
    if winner == "float":
        floats = [float(v) for v in values]
        return min(floats), max(floats)
    # iso_date strings sort chronologically; string columns sort lexically.
    return min(values), max(values)


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[tuple[int, dict[str, Any]]], bool]:
    non_null: list[tuple[int, str, str, Any]] = []
    null_count = 0
    for line, raw in cells:
        text = None if raw is None else raw.strip()
        if not text:
            null_count += 1
            continue
        kind, parsed = _classify(text)
        non_null.append((line, text, kind, parsed))

    counts = Counter(kind for _, _, kind, _ in non_null)
    if counts.get("float") and counts.get("int"):
        counts["float"] += counts.pop("int")
    winner = _winner(counts)

    drift: list[tuple[int, dict[str, Any]]] = []
    conforming: list[tuple[str, Any]] = []
    for line, text, kind, parsed in non_null:
        if _conforms(kind, winner):
            conforming.append((text, parsed))
        else:
            drift.append(
                (
                    line,
                    {
                        "line": line,
                        "column": name,
                        "value": text,
                        "expected_type": winner,
                        "actual_type": kind,
                    },
                )
            )

    low, high = _bounds(winner, [(t, p) for t, p in conforming])
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    column = {
        "index": index,
        "name": name,
        "type": winner,
        "non_null_count": len(non_null),
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({text for _, text, _, _ in non_null}),
        "min": low,
        "max": high,
    }
    high_null = bool(row_count) and null_rate > high_null_threshold
    return column, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  A column is high-null when its
    null rate is strictly greater than ``high_null_threshold``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    dialect = _sniff_dialect(text, delimiter)
    records = _iter_records(text, dialect)
    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    header_line, header = records[0]
    names = [cell.strip() for cell in header]
    width = len(names)
    data = records[1:]
    row_count = len(data)

    ragged: list[dict[str, Any]] = []
    for line, row in data:
        if len(row) != width:
            ragged.append({"line": line, "expected": width, "actual": len(row)})

    seen: dict[str, list[int]] = {}
    for position, name in enumerate(names):
        seen.setdefault(name, []).append(position)
    duplicates = [
        {"name": name, "indices": positions, "lines": [header_line]}
        for name, positions in seen.items()
        if len(positions) > 1
    ]

    columns: list[dict[str, Any]] = []
    drift_all: list[tuple[int, int, dict[str, Any]]] = []
    high_null_columns: list[str] = []
    for index, name in enumerate(names):
        cells = [
            (line, row[index] if index < len(row) else None) for line, row in data
        ]
        column, drift, high_null = _profile_column(
            index, name, cells, row_count, high_null_threshold
        )
        columns.append(column)
        drift_all.extend((line, index, item) for line, item in drift)
        if high_null:
            high_null_columns.append(name)

    drift_all.sort(key=lambda entry: (entry[0], entry[1]))
    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null_columns,
            "type_drift": [item for _, _, item in drift_all],
        },
    }
