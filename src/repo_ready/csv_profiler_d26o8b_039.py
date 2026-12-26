"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  The first non-blank record is the header;
every later non-blank record is a data row.  Blank lines are skipped.

Dialect
-------
Unless ``delimiter`` is given, it is chosen from ``,``, ``\\t``, ``;`` and
``|`` as the candidate that splits the header line into the most fields
(ties go to the earlier candidate).  The quote character is always ``"``.

Types
-----
Each cell is stripped of surrounding whitespace.  Empty cells and the tokens
``null``, ``none``, ``na`` and ``n/a`` (case-insensitive) are nulls.  Other
values are classified as ``bool`` (``true``/``false``), ``int``, ``float``,
``iso_date`` (``YYYY-MM-DD``) or ``string``.

A column's type is its most frequent value type, where ``int`` values count
towards ``float`` when the column holds any ``float`` value.  Ties go to the
earlier type in :data:`TYPES`; a column without non-null values is
``string``.  ``min`` and ``max`` are taken over the values matching the column
type (dates as ISO strings) and are ``None`` when there are none.

Anomalies
---------
``ragged_rows``
    Rows whose field count differs from the header's.  Missing cells count
    as nulls and extra cells are ignored.
``duplicate_headers``
    Header names (after stripping) used by more than one column.
``high_null_columns``
    Columns whose null rate is at least ``null_threshold``.
``type_drift``
    Non-null cells whose type does not match their column's type.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines do not shift later rows.  Columns are reported
in header order with 1-based ``index`` values, and anomaly lists are sorted by
line and column, so reports are fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    """Return the type name of a stripped, non-null cell value."""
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


def _convert(value: str, kind: str) -> object:
    """Convert a value matching column type ``kind`` to a comparable value."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value


def _column_type(type_counts: Counter) -> str:
    if not type_counts:
        return "string"
    counts = dict(type_counts)
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    return max(counts, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _matches(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type, column_type) == ("int", "float")


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")

    def field_count(candidate: str) -> int:
        return len(next(csv.reader([first_line], delimiter=candidate), []))

    return max(DELIMITERS, key=lambda candidate: (field_count(candidate), -DELIMITERS.index(candidate)))


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        is_blank = len(fields) <= 1 and not "".join(fields).strip()
        if not is_blank:
            records.append((start_line, [field.strip() for field in fields]))
    return records


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect``, ``header``, ``header_line``, ``row_count``,
    ``columns`` (one profile per header column, in order) and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    anomalies: dict[str, list[dict]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    report["header"] = header
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    for line, fields in rows:
        if len(fields) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(fields)})

    for index, name in enumerate(header, start=1):
        cells = [(line, fields[index - 1] if index <= len(fields) else "") for line, fields in rows]
        present = [(line, value, _classify(value)) for line, value in cells if not _is_null(value)]
        kind = _column_type(Counter(value_type for _, _, value_type in present))
        matching = [_convert(value, kind) for _, value, value_type in present if _matches(value_type, kind)]
        null_count = len(cells) - len(present)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": kind,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(matching) if matching else None,
                "max": max(matching) if matching else None,
            }
        )
        if cells and null_rate >= null_threshold:
            anomalies["high_null_columns"].append({"column": name, "index": index, "null_rate": null_rate})
        for line, value, value_type in present:
            if not _matches(value_type, kind):
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected": kind,
                        "actual": value_type,
                    }
                )

    anomalies["type_drift"].sort(key=lambda issue: (issue["line"], issue["index"]))
    return report
