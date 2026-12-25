"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module, sniffs the
delimiter, and infers a schema for every column: its type (``int``,
``float``, ``bool``, ``iso_date`` or ``string``), null rate, distinct count,
and min/max bounds.  It also reports data-quality anomalies:

* ``ragged_row`` -- a data row whose field count differs from the header;
* ``duplicate_header`` -- a header name used by more than one column;
* ``high_null_column`` -- a column whose null rate exceeds a threshold;
* ``type_drift`` -- a cell whose type disagrees with its column's type.

Line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at the line where it starts.
The report contains only JSON-native values, lists columns in header order,
and sorts anomalies by line, column index and kind, so the same input always
yields the same report.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

TYPES = ("bool", "int", "float", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 64 * 1024
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = {"true": True, "false": False}
_KIND_ORDER = ("duplicate_header", "ragged_row", "type_drift", "high_null_column")


def is_null(value: str) -> bool:
    """Return True when ``value`` is an empty or conventional null token."""
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the type name of a single non-null cell value."""
    text = value.strip()
    if text.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if _DATE_RE.match(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def sniff_delimiter(text: str) -> str:
    """Return the most likely delimiter of ``text``, defaulting to a comma."""
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _infer_column_type(type_counts: Counter[str]) -> str:
    """Pick the dominant type; ints widen to float when floats are present."""
    if not type_counts:
        return "string"
    counts = Counter(type_counts)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    return max(TYPES, key=lambda name: (counts.get(name, 0), -TYPES.index(name)))


def _effective_type(value_type: str, column_type: str) -> str:
    if value_type == "int" and column_type == "float":
        return "float"
    return value_type


def _coerce(text: str, column_type: str) -> Any:
    if column_type == "bool":
        return _BOOL_VALUES[text.lower()]
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    return text


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_end = 0
    for row in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if row and any(field.strip() for field in row):
            records.append((start_line, row))
    return records


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Profile one column given ``(line, raw_value_or_None)`` cells."""
    values = [(line, raw.strip()) for line, raw in cells if raw is not None and not is_null(raw)]
    typed = [(line, text, classify_value(text)) for line, text in values]
    column_type = _infer_column_type(Counter(value_type for _, _, value_type in typed))

    conforming = []
    drift: list[dict[str, Any]] = []
    for line, text, value_type in typed:
        effective = _effective_type(value_type, column_type)
        if effective == column_type:
            conforming.append(_coerce(text, column_type))
        else:
            drift.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "column_index": index,
                    "expected": column_type,
                    "actual": value_type,
                    "value": text,
                }
            )

    row_count = len(cells)
    null_count = row_count - len(values)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "row_count": row_count,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({text for _, text in values}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
    }
    return profile, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The first non-blank record is the header.  ``delimiter`` overrides
    sniffing.  A column is flagged ``high_null_column`` when its null rate is
    strictly greater than ``high_null_threshold``.  Short ragged rows count
    their missing cells as nulls; extra cells are ignored by column profiles.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    resolved_delimiter = delimiter if delimiter is not None else sniff_delimiter(text)
    records = _read_records(text, resolved_delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": resolved_delimiter, "quotechar": '"', "has_header": bool(records)},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    header = [name.strip() for name in header]
    rows = records[1:]
    anomalies: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "column_index": indexes[1],
                    "column_indexes": indexes,
                }
            )

    width = len(header)
    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "column_index": None,
                    "expected_fields": width,
                    "actual_fields": len(row),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else None) for line, row in rows]
        profile, drift = _profile_column(index, name, cells)
        columns.append(profile)
        anomalies.extend(drift)
        if rows and profile["null_rate"] > high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": None,
                    "column": name,
                    "column_index": index,
                    "null_rate": profile["null_rate"],
                    "threshold": high_null_threshold,
                }
            )

    anomalies.sort(
        key=lambda item: (
            item["line"] is None,
            item["line"] or 0,
            -1 if item["column_index"] is None else item["column_index"],
            _KIND_ORDER.index(item["kind"]),
        )
    )
    report.update(
        header_line=header_line,
        row_count=len(rows),
        columns=columns,
        anomalies=anomalies,
    )
    return report
