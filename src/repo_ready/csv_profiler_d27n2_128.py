"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the standard :mod:`csv` module only and
returns a plain :class:`dict` (JSON-serializable, columns in header order):

- ``dialect``: delimiter and quote character (sniffed from a fixed candidate
  set, falling back to ``","``);
- ``header``: column names and the 1-based line of the header record;
- ``columns``: per-column inferred type (``int``, ``float``, ``bool``,
  ``iso_date`` or ``string``), null count and rate, distinct count, and
  min/max bounds;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each carrying exact 1-based line numbers.

Rules
-----
* Blank (or whitespace-only) lines are skipped (they still advance the line counter).
* A cell is *null* when it is empty after stripping whitespace.  Cells that
  are missing because a row is too short count as null at that row's line.
* Extra cells in over-long rows are ignored for profiling but the row is
  reported as ragged.
* The column type is the most common type among its non-null cells.  An
  ``int`` cell counts as ``float`` once the column holds at least one
  ``float`` cell.  Ties go to the type that comes first in ``TYPE_ORDER``.
* Every other non-null cell is type drift and is reported with its line.
* A column whose cells are all null is typed ``string``.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import json
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv", "profile_csv_json", "TYPE_ORDER", "DEFAULT_HIGH_NULL_THRESHOLD"]

TYPE_ORDER: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_DIALECT_CANDIDATES = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the raw type of a non-null, stripped cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_dialect(text: str) -> dict[str, str]:
    default = {"delimiter": ",", "quotechar": '"'}
    sample = text[:4096]
    if not sample.strip():
        return default
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=_DIALECT_CANDIDATES)
    except csv.Error:
        return default
    return {
        "delimiter": dialect.delimiter,
        "quotechar": dialect.quotechar or '"',
    }


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar
    )
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        records.append((start, row))
    return records


def _column_profile(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    row_count: int,
    high_null_threshold: float,
    header_line: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Profile one column.

    ``cells`` holds ``(line, stripped_value_or_None)`` for every data row,
    where ``None`` marks a null (empty or missing) cell.
    """
    non_null = [(line, value) for line, value in cells if value is not None]
    null_lines = [line for line, value in cells if value is None]
    null_count = len(null_lines)
    null_rate = (null_count / row_count) if row_count else 0.0

    raw_types = {line: _classify(value) for line, value in non_null}
    counts = Counter(raw_types.values())
    merged_float = counts.get("float", 0) > 0

    def effective(line: int) -> str:
        kind = raw_types[line]
        return "float" if (kind == "int" and merged_float) else kind

    eff_counts = Counter(effective(line) for line, _ in non_null)
    if eff_counts:
        dominant = max(
            eff_counts,
            key=lambda kind: (eff_counts[kind], -TYPE_ORDER.index(kind)),
        )
    else:
        dominant = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[tuple[int, str]] = []
    for line, value in non_null:
        if effective(line) == dominant:
            conforming.append((line, value))
        else:
            drift.append(
                {
                    "column": name,
                    "index": index,
                    "line": line,
                    "value": value,
                    "expected_type": dominant,
                    "actual_type": effective(line),
                }
            )

    min_value: Any = None
    max_value: Any = None
    if conforming and dominant != "bool":
        if dominant == "int":
            numbers = [int(value) for _, value in conforming]
        elif dominant == "float":
            numbers = [float(value) for _, value in conforming]
        else:
            numbers = None
        if numbers is not None:
            min_value, max_value = min(numbers), max(numbers)
        else:
            texts = [value for _, value in conforming]
            min_value, max_value = min(texts), max(texts)

    profile = {
        "index": index,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": round(null_rate, 6),
        "distinct_count": len({value for _, value in non_null}),
        "min": min_value,
        "max": max_value,
        "drift_count": len(drift),
    }

    high_null = None
    if row_count and null_rate >= high_null_threshold:
        high_null = {
            "column": name,
            "index": index,
            "null_rate": round(null_rate, 6),
            "header_line": header_line,
            "empty_lines": sorted(null_lines),
        }
    return profile, drift, high_null


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-ready report."""
    dialect = _sniff_dialect(text)
    records = _read_records(text, dialect["delimiter"], dialect["quotechar"])

    if not records:
        return {
            "dialect": dialect,
            "header": {"names": [], "line": None},
            "row_count": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    header_line, raw_header = records[0]
    names = [field.strip() for field in raw_header]
    width = len(names)
    data = records[1:]
    row_count = len(data)

    ragged_rows: list[dict[str, Any]] = []
    for line, row in data:
        if len(row) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(row)})

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "indices": idxs, "line": header_line}
        for name, idxs in sorted(positions.items())
        if len(idxs) > 1
    ]

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        cells: list[tuple[int, str | None]] = []
        for line, row in data:
            if index < len(row):
                value = row[index].strip()
                cells.append((line, value if value else None))
            else:
                cells.append((line, None))
        profile, drift, high_null = _column_profile(
            index, name, cells, row_count, high_null_threshold, header_line
        )
        columns.append(profile)
        type_drift.extend(drift)
        if high_null is not None:
            high_null_columns.append(high_null)

    return {
        "dialect": dialect,
        "header": {"names": names, "line": header_line},
        "row_count": row_count,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }


def profile_csv_json(text: str, **kwargs: Any) -> str:
    """Return :func:`profile_csv` output as deterministic JSON text."""
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
