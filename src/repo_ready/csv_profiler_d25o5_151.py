"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib ``csv`` module, treats the
first non-blank record as the header and returns a JSON-serializable report:

- ``dialect``: the delimiter used (sniffed from ``,;\\t|`` unless given);
- ``columns``: one entry per header column, in header order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct count and min/max bounds;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each with the exact 1-based physical line numbers.

A column's type is the most common type among its non-null values (ties go to
the earlier type in ``TYPE_ORDER``); ``int`` values count as ``float`` when a
column holds both. Non-null values of any other type are type drift and are
excluded from the min/max bounds. Columns without values are ``string``.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
SNIFF_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_CHARS = 8192
DEFAULT_DELIMITER = ","
DEFAULT_NULL_THRESHOLD = 0.5

RAGGED_ROW = "ragged_row"
DUPLICATE_HEADER = "duplicate_header"
HIGH_NULL = "high_null"
TYPE_DRIFT = "type_drift"

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def infer_value_type(value: str) -> str:
    """Return the type name of a single non-null cell value."""
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in BOOL_TOKENS:
        return "bool"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, column_type: str) -> Any:
    text = value.strip()
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return BOOL_TOKENS[text.lower()]
    # ISO dates order correctly as strings.
    return text


def _conforms(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _column_type(type_counts: dict[str, int]) -> str:
    counts = dict(type_counts)
    if counts.get("int") and counts.get("float"):
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(TYPE_ORDER, key=lambda name: (counts.get(name, 0), -TYPE_ORDER.index(name)))


def detect_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_CHARS], delimiters=SNIFF_DELIMITERS)
    except csv.Error:
        return DEFAULT_DELIMITER
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for each non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    Columns whose null rate is at least ``null_threshold`` are reported as
    high-null. Missing trailing cells in short rows count as nulls; extra
    cells in long rows are ignored apart from the ragged-row anomaly.
    """
    used_delimiter = delimiter or detect_delimiter(text)
    records = _read_records(text, used_delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": used_delimiter},
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies: list[dict[str, Any]] = []

    first_index: dict[str, int] = {}
    for index, name in enumerate(header, start=1):
        if name in first_index:
            anomalies.append(
                {
                    "kind": DUPLICATE_HEADER,
                    "lines": [header_line],
                    "column": index,
                    "name": name,
                    "message": f"header {name!r} duplicates column {first_index[name]}",
                }
            )
        else:
            first_index[name] = index

    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                {
                    "kind": RAGGED_ROW,
                    "lines": [line],
                    "column": None,
                    "name": None,
                    "message": f"expected {width} fields, found {len(row)}",
                }
            )

    columns = []
    for index, name in enumerate(header, start=1):
        cells = [(line, row[index - 1] if index <= len(row) else "") for line, row in rows]
        null_lines = [line for line, value in cells if is_null(value)]
        typed = [(line, value, infer_value_type(value)) for line, value in cells if not is_null(value)]
        type_counts: dict[str, int] = {}
        for _, _, value_type in typed:
            type_counts[value_type] = type_counts.get(value_type, 0) + 1
        column_type = _column_type(type_counts)

        bounds = []
        for line, value, value_type in typed:
            if _conforms(value_type, column_type):
                bounds.append(_convert(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": TYPE_DRIFT,
                        "lines": [line],
                        "column": index,
                        "name": name,
                        "message": f"value {value.strip()!r} is {value_type}, column is {column_type}",
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 4) if rows else 0.0
        if rows and null_rate >= null_threshold:
            anomalies.append(
                {
                    "kind": HIGH_NULL,
                    "lines": null_lines,
                    "column": index,
                    "name": name,
                    "message": f"null rate {null_rate} >= threshold {null_threshold}",
                }
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value.strip() for _, value, _ in typed}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = sorted(
        anomalies, key=lambda item: ((item["lines"] or [0])[0], item["column"] or 0, item["kind"])
    )
    return report
