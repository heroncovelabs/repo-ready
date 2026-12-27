"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib ``csv`` module, treats the
first record as the header and returns a JSON-serializable report:

- ``dialect``: the delimiter used (sniffed from ``,;\\t|`` unless given);
- ``columns``: one profile per header column, in header order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct non-null count and min/max bounds;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells.

Every line number is the 1-based physical line on which the record starts,
so records containing quoted newlines are reported where they begin. Blank
lines are skipped and do not count as rows.

A column's type is the most common kind among its non-null values (ints
count towards ``float`` when floats are present; ties go to the earlier kind
in ``TYPE_ORDER``). Values whose kind does not fit that type are reported as
type drift; every kind fits ``string``.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from typing import Any

INT = "int"
FLOAT = "float"
BOOL = "bool"
ISO_DATE = "iso_date"
STRING = "string"

TYPE_ORDER: tuple[str, ...] = (INT, FLOAT, BOOL, ISO_DATE, STRING)

DEFAULT_NULL_VALUES = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
SNIFF_DELIMITERS = ",;\t|"
NULL_RATE_DIGITS = 6

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = {"true": True, "false": False}


def classify_value(value: str) -> str:
    """Return the most specific kind of a non-null, stripped cell value."""
    if _INT_RE.match(value):
        return INT
    if _FLOAT_RE.match(value):
        return FLOAT
    if value.lower() in _BOOL_VALUES:
        return BOOL
    if _ISO_DATE_RE.match(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == STRING or (kind == INT and column_type == FLOAT)


def _infer_type(kinds: list[str]) -> str:
    if not kinds:
        return STRING
    counts = {kind: kinds.count(kind) for kind in TYPE_ORDER}
    if counts[FLOAT]:
        counts[FLOAT] += counts[INT]
        counts[INT] = 0
    return max(TYPE_ORDER, key=lambda kind: (counts[kind], -TYPE_ORDER.index(kind)))


def _parse(value: str, column_type: str) -> Any:
    if column_type == INT:
        return int(value)
    if column_type == FLOAT:
        return float(value)
    if column_type == BOOL:
        return _BOOL_VALUES[value.lower()]
    return value  # ISO dates order correctly as strings.


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    start = reader.line_num + 1
    for row in reader:
        if any(cell.strip() for cell in row):
            records.append((start, row))
        start = reader.line_num + 1
    return records


def _duplicate_headers(header: list[str], line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    return [
        {"line": line, "name": name, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_values: frozenset[str] = DEFAULT_NULL_VALUES,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    Cells are stripped before analysis; a cell is null when its lower-cased
    value is in ``null_values``. Cells missing from short rows count as null
    and cells beyond the header width are ignored (both rows are reported as
    ragged). A column is high-null when its null rate is at least
    ``high_null_threshold`` and it has at least one row.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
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
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    width = len(header)
    anomalies = report["anomalies"]
    anomalies["duplicate_headers"] = _duplicate_headers(header, header_line)

    # Per column: (line, value) for every non-null cell.
    present: list[list[tuple[int, str]]] = [[] for _ in header]
    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(row)})
        for index, cell in enumerate(row[:width]):
            value = cell.strip()
            if value.lower() not in null_values:
                present[index].append((line, value))

    row_count = len(rows)
    for index, name in enumerate(header):
        cells = present[index]
        kinds = [classify_value(value) for _, value in cells]
        column_type = _infer_type(kinds)
        fitting = []
        for (line, value), kind in zip(cells, kinds):
            if _fits(kind, column_type):
                fitting.append(_parse(value, column_type))
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": index + 1,
                        "name": name,
                        "value": value,
                        "expected": column_type,
                        "actual": kind,
                    }
                )
        null_count = row_count - len(cells)
        null_rate = round(null_count / row_count, NULL_RATE_DIGITS) if row_count else 0.0
        report["columns"].append(
            {
                "index": index + 1,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in cells}),
                "min": min(fitting) if fitting else None,
                "max": max(fitting) if fitting else None,
            }
        )
        if row_count and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": index + 1, "name": name, "null_rate": null_rate}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["column"]))
    report["row_count"] = row_count
    report["column_count"] = width
    return report
