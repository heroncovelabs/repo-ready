"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; blank lines are skipped.

Dialect
-------
Unless a delimiter is given, it is chosen from ``,``, ``;``, tab and ``|`` as
the candidate that splits the header record into the most fields (ties go to
the earlier candidate).  A leading UTF-8 byte order mark is ignored.

Column schema
-------------
Cells are stripped of surrounding whitespace.  Empty cells and the tokens
``null``, ``none``, ``na`` and ``n/a`` (case-insensitive) are nulls.  Every
other cell is classified as ``bool`` (``true``/``false``), ``int``,
``float``, ``iso_date`` (``YYYY-MM-DD``) or ``string``.  A column's type is
its most common kind, where ints count as floats once any float is present;
ties go to the earlier kind in that list.  A column without values is
``string``.  ``min``/``max`` cover the values that match the column type,
compared numerically, chronologically (ISO dates sort as text) or
lexicographically.  Rows shorter than the header contribute nulls for their
missing cells; extra cells are ignored.

Anomalies
---------
``ragged_rows``
    Records whose field count differs from the header's.
``duplicate_headers``
    Header names (after stripping) used by more than one column.
``high_null_columns``
    Columns whose null rate exceeds ``null_threshold``.
``type_drift``
    Cells whose kind is incompatible with the column type.

Line numbers are 1-based physical lines of the input; a record spanning
several lines is reported at the line where it starts.  Column ``index``
values are 0-based.  Columns are reported in header order and every anomaly
list is sorted by line and column, so output is fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
TYPES = ("bool", "int", "float", "iso_date", "string")

_BOM = chr(0xFEFF)
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a cell, or ``None`` when it is null."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in ("true", "false"):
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


def _convert(text: str, column_type: str) -> Any:
    if column_type == "bool":
        return text.lower() == "true"
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    return text


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds: Counter) -> str:
    if not kinds:
        return "string"
    merged = Counter(kinds)
    if merged["float"]:
        merged["float"] += merged.pop("int", 0)
    return max(TYPES, key=lambda kind: (merged[kind], -TYPES.index(kind)))


def _detect_delimiter(text: str) -> str:
    def header_width(delimiter: str) -> int:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        return len(next((row for row in reader if row), []))

    return max(DELIMITER_CANDIDATES, key=lambda d: (header_width(d), -DELIMITER_CANDIDATES.index(d)))


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for row in reader:
        if row:
            records.append((previous_line + 1, row))
        previous_line = reader.line_num
    return records


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"', "header_line": None},
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []},
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["dialect"]["header_line"] = header_line
    report["row_count"] = len(rows)
    report["column_count"] = len(header)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "indexes": indexes, "line": header_line}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    for line, row in rows:
        if len(row) != len(header):
            anomalies["ragged_rows"].append({"line": line, "expected": len(header), "actual": len(row)})

    for index, name in enumerate(header):
        cells = [(line, row[index].strip() if index < len(row) else "") for line, row in rows]
        typed = [(line, cell, classify_value(cell)) for line, cell in cells]
        values = [(line, cell, kind) for line, cell, kind in typed if kind is not None]
        kinds = Counter(kind for _, _, kind in values)
        column_type = _infer_type(kinds)
        conforming = [_convert(cell, column_type) for _, cell, kind in values if _matches(kind, column_type)]
        null_count = len(cells) - len(values)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0

        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "type_counts": {kind: kinds[kind] for kind in TYPES if kinds[kind]},
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({cell for _, cell, _ in values}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )
        if null_rate > null_threshold:
            anomalies["high_null_columns"].append({"index": index, "name": name, "null_rate": null_rate})
        for line, cell, kind in values:
            if not _matches(kind, column_type):
                anomalies["type_drift"].append(
                    {"line": line, "index": index, "name": name, "value": cell, "expected": column_type, "actual": kind}
                )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report
