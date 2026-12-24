"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; blank lines are skipped but still counted for line numbers.

Dialect
-------
Unless a ``delimiter`` is given, the delimiter is the candidate among
``,``, tab, ``;`` and ``|`` that splits the header into the most fields
(ties go to the earlier candidate).

Value types
-----------
Each cell is stripped of surrounding whitespace.  Empty cells, missing cells
of short rows and the tokens ``null``, ``none``, ``na`` and ``n/a`` (any case)
are nulls.  Every other value is classified as the first matching type:

``int``
    Optional sign followed by digits.
``float``
    Decimal or exponent notation (``nan`` and ``inf`` are not floats).
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (any case).
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is the most common value type, with ``int`` values counted
as ``float`` when the column holds any float.  Ties go to the type listed
first above; a column without values is ``string``.  ``min`` and ``max`` are
computed over values of the column's type (``int`` values included for
``float`` columns) and are ``None`` when there are none.

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name already used by an earlier column.
``high_null``
    A column whose null rate is at least ``null_threshold``; reported at the
    header line with the lines of every null cell.
``type_drift``
    A value whose type does not match its column's type.

Every anomaly carries the exact 1-based physical ``line`` where its record
starts.  Columns keep header order and anomalies are sorted by line, column
index and kind, so reports are fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITER_CANDIDATES", "TYPE_ORDER", "profile_csv"]

DELIMITER_CANDIDATES = (",", "\t", ";", "|")
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
_BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.lower() in _NULL_TOKENS


def _classify(value: str) -> str:
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_TOKENS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, kind: str) -> object:
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return _BOOL_TOKENS[value.lower()]
    return value


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _detect_delimiter(text: str) -> str:
    best, best_width = DELIMITER_CANDIDATES[0], 0
    for candidate in DELIMITER_CANDIDATES:
        rows = csv.reader(io.StringIO(text), delimiter=candidate)
        header = next((row for row in rows if row), [])
        if len(header) > best_width:
            best, best_width = candidate, len(header)
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    start = 1
    for row in reader:
        if row:
            records.append((start, [field.strip() for field in row]))
        start = reader.line_num + 1
    return records


def _infer_type(counts: Counter) -> str:
    if not counts:
        return "string"
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(TYPE_ORDER, key=lambda kind: (counts[kind], -TYPE_ORDER.index(kind)))


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report holds ``dialect`` (``delimiter`` and ``quotechar``), the
    ``header`` names, ``row_count``, one entry per column in ``columns`` and
    the sorted ``anomalies`` list.
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    width = len(header)
    anomalies = []

    seen = set()
    for index, name in enumerate(header):
        if name in seen:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "index": index, "column": name}
            )
        seen.add(name)

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected_fields": width,
                    "actual_fields": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        null_lines = [line for line, value in cells if _is_null(value)]
        values = [(line, value, _classify(value)) for line, value in cells if not _is_null(value)]
        column_type = _infer_type(Counter(kind for _, _, kind in values))

        bounds = [_convert(value, kind) for _, value, kind in values if _matches(kind, column_type)]
        if column_type == "float":
            bounds = [float(bound) for bound in bounds]
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in values}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

        if rows and null_rate >= null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "index": index,
                    "column": name,
                    "null_rate": null_rate,
                    "null_lines": null_lines,
                }
            )
        for line, value, kind in values:
            if not _matches(kind, column_type):
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "index": index,
                        "column": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

    anomalies.sort(key=lambda item: (item["line"], item.get("index", -1), item["kind"]))
    report.update(header=header, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
