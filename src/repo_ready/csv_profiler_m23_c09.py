"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank row is the header; every later non-blank row is
a data row.  Blank lines are skipped.

Dialect
-------
When no ``delimiter`` is given, each candidate in :data:`CANDIDATE_DELIMITERS`
is tried on the header row and the one that splits it into the most fields
wins; ties go to the earlier candidate, and ``","`` is the fallback.

Schema
------
Cells are stripped of surrounding whitespace.  A cell is null when it is empty
or one of :data:`NULL_TOKENS` (case-insensitive); cells missing from short
rows are null too.  Every other cell is classified as ``bool`` (``true`` or
``false``), ``int``, ``float``, ``iso_date`` (a valid ``YYYY-MM-DD`` date) or
``string``, in that order.

A column's type is its most common non-null kind, where ``int`` values count
as ``float`` once the column holds any ``float``.  Ties go to the kind listed
first in :data:`TYPES`; a column without non-null values is ``string``.
``min`` and ``max`` are taken over the values that match the column type:
numbers for ``int``/``float``, booleans for ``bool`` and strings otherwise.

Anomalies
---------
``duplicate_header``
    A header name repeats an earlier one; reported at the header line.
``ragged_row``
    A data row has a different number of fields than the header.
``high_null``
    A column's null rate is at least ``null_threshold``; reported at the
    header line.
``type_drift``
    A non-null cell does not match its column's type.

Line numbers are 1-based physical lines of the input; a row spanning several
lines (quoted newlines) is reported at its first line.  Anomalies are sorted
by line, then column position, then kind.  Reports contain only JSON types and
are fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = [
    "CANDIDATE_DELIMITERS",
    "NULL_TOKENS",
    "TYPES",
    "classify_value",
    "profile_csv",
]

CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str | None:
    """Return the kind of a single cell, or ``None`` when it is null."""
    if _is_null(value):
        return None
    text = value.strip()
    if text.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every non-blank row."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if not fields or all(not field.strip() for field in fields):
            continue
        rows.append((start_line, fields))
    return rows


def _sniff_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best, best_width = ",", 1
    for candidate in CANDIDATE_DELIMITERS:
        fields = next(csv.reader([first_line], delimiter=candidate), [])
        if len(fields) > best_width:
            best, best_width = candidate, len(fields)
    return best


def _column_type(kinds: Counter) -> str:
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    present = [kind for kind in TYPES if counts[kind]]
    if not present:
        return "string"
    return max(present, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _typed_value(text: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    rows = _read_rows(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not rows:
        return report

    header_line, header = rows[0]
    data_rows = rows[1:]
    names = [name.strip() for name in header]
    width = len(names)
    anomalies: list[tuple[tuple[int, int, str], dict]] = []

    def add(kind: str, line: int, position: int, message: str) -> None:
        column = names[position - 1] if position else None
        entry = {"kind": kind, "line": line, "column": column, "message": message}
        anomalies.append(((line, position, kind), entry))

    first_position: dict[str, int] = {}
    for position, name in enumerate(names, start=1):
        if name in first_position:
            add(
                "duplicate_header",
                header_line,
                position,
                f"header {name!r} at position {position} repeats position "
                f"{first_position[name]}",
            )
        else:
            first_position[name] = position

    for line, fields in data_rows:
        if len(fields) != width:
            add("ragged_row", line, 0, f"expected {width} fields, got {len(fields)}")

    row_count = len(data_rows)
    for position, name in enumerate(names, start=1):
        cells = [
            (line, fields[position - 1].strip() if position <= len(fields) else "")
            for line, fields in data_rows
        ]
        classified = [(line, value, classify_value(value)) for line, value in cells]
        present = [(line, value, kind) for line, value, kind in classified if kind]
        column_type = _column_type(Counter(kind for _, _, kind in present))
        null_count = row_count - len(present)
        null_rate = round(null_count / row_count, 4) if row_count else 0.0

        typed = []
        for line, value, kind in present:
            if _matches(kind, column_type):
                typed.append(_typed_value(value, column_type))
            else:
                add(
                    "type_drift",
                    line,
                    position,
                    f"expected {column_type}, got {kind}: {value!r}",
                )
        if row_count and null_rate >= null_threshold:
            add(
                "high_null",
                header_line,
                position,
                f"null rate {null_rate} >= threshold {null_threshold}",
            )

        report["columns"].append(
            {
                "index": position,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(typed) if typed else None,
                "max": max(typed) if typed else None,
            }
        )

    report["header_line"] = header_line
    report["row_count"] = row_count
    report["anomalies"] = [entry for _, entry in sorted(anomalies, key=lambda a: a[0])]
    return report
