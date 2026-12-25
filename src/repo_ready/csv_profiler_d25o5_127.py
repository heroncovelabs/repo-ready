"""Profile CSV text and detect data-quality anomalies.

Pure standard library (``csv`` for parsing).  :func:`profile_csv` reads CSV
text whose first non-blank record is the header and returns a deterministic,
JSON-serialisable report.

Dialect
    The delimiter is the candidate in :data:`DELIMITERS` that occurs most
    often in the first non-blank line (ties go to the earlier candidate, and
    ``,`` is used when none occurs) unless ``delimiter`` is given.  Fields are
    quoted with ``"``.

Values
    Cells are stripped of surrounding whitespace.  A cell is null when it is
    empty or one of :data:`NULL_TOKENS` (case-insensitive).  A non-null cell
    has the first matching kind of:

    - ``bool``: ``true`` or ``false`` (case-insensitive);
    - ``int``: optional sign and decimal digits;
    - ``float``: a finite decimal number with a fraction and/or exponent;
    - ``iso_date``: a valid ``YYYY-MM-DD`` calendar date;
    - ``string``: anything else.

Columns
    Columns follow header order and are numbered from 1 (``position``).  A
    column's type is its most common kind, with ``int`` cells counted as
    ``float`` when the column holds any ``float`` cell; ties go to the
    earlier kind in :data:`TYPES`, and a column without non-null cells is a
    ``string`` column.  ``min`` and ``max`` are taken over the cells that
    conform to that type (numbers numerically, dates and strings as text,
    booleans with ``false < true``) and are ``None`` when no cell conforms.
    ``distinct_count`` counts distinct non-null stripped cells, and
    ``null_rate`` is the null share of data rows, rounded to six places.
    Cells missing from short rows count as null; extra cells are ignored.

Anomalies (line numbers are 1-based physical lines of the input; a record
spanning several lines is reported at its first line)

``ragged_rows``
    A data row whose field count differs from the header's.
``duplicate_headers``
    A header name used by more than one column, with every position.
``high_null_columns``
    A column whose null rate is at least ``high_null_threshold``, with the
    lines of its null cells.
``type_drift``
    A non-null cell that does not conform to its column's type.

Blank lines are skipped.  Empty input yields a report with no columns.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def detect_delimiter(text: str) -> str:
    """Return the delimiter candidate that occurs most in the first non-blank line."""
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first_line.count(candidate) for candidate in DELIMITERS]
    best = max(counts, default=0)
    return DELIMITERS[counts.index(best)] if best else ","


def is_null(value: str) -> bool:
    """Return whether a stripped cell counts as null."""
    return value.lower() in NULL_TOKENS


def infer_kind(value: str) -> str:
    """Return the kind of a stripped, non-null cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _column_type(kinds: Counter[str]) -> str:
    if not kinds:
        return "string"
    counts = kinds.copy()
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _convert(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if any(field.strip() for field in fields):
            records.append((start_line, fields))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serialisable report."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = detect_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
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

    header_line, header_fields = records[0]
    header = [field.strip() for field in header_fields]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected_fields": len(header), "actual_fields": len(fields)}
            )

    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        position = index + 1
        cells = [(line, fields[index].strip() if index < len(fields) else "") for line, fields in rows]
        null_lines = [line for line, value in cells if is_null(value)]
        values = [(line, value, infer_kind(value)) for line, value in cells if not is_null(value)]
        column_type = _column_type(Counter(kind for _, _, kind in values))

        conforming = []
        for line, value, kind in values:
            if _conforms(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                drift.append(
                    {
                        "line": line,
                        "column": name,
                        "position": position,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "position": position,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in values}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "position": position, "null_rate": null_rate, "null_lines": null_lines}
            )

    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["position"]))
    return report
