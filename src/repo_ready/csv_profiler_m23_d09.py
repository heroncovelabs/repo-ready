"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; every following non-blank record is a data row.

Dialect
-------
Unless a ``delimiter`` is given, it is sniffed from the text among ``,``,
``;``, tab and ``|`` with :class:`csv.Sniffer`, falling back to ``,``.

Schema
------
Each cell is stripped of surrounding whitespace and classified as ``null``
(empty or one of :data:`NULL_TOKENS`, case-insensitive), ``int``, ``float``,
``bool`` (``true``/``false``/``yes``/``no``), ``iso_date`` (``YYYY-MM-DD``) or
``string``.  A column's type is its most common non-null kind, ties broken by
:data:`TYPES` order; a column holding only ``int`` and ``float`` values is a
``float`` column, and a column with no values is a ``string`` column.  Missing
cells of short rows count as nulls.  ``min`` and ``max`` are computed over the
values that conform to the column type (ISO dates are reported as strings).

Anomalies
---------
``duplicate_header``
    A header name repeats an earlier one; reported on the header line.
``high_null_column``
    A column's null rate exceeds ``high_null_threshold``; reported on the
    header line.
``ragged_row``
    A data row has a different number of fields than the header.
``type_drift``
    A non-null cell does not conform to its column type.

Every anomaly has ``kind``, the 1-based physical ``line`` where the record
starts, the 1-based ``column`` index (``None`` for ``ragged_row``),
``column_name`` and ``message``.  Anomalies are sorted by line, column and
kind; columns are listed in header order.  Output is fully deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_CANDIDATE_DELIMITERS = ",;\t|"
_DEFAULT_DELIMITER = ","
_TRUE_TOKENS = frozenset({"true", "yes"})
_FALSE_TOKENS = frozenset({"false", "no"})
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = {"duplicate_header": 0, "high_null_column": 1, "ragged_row": 2, "type_drift": 3}


def _classify(value: str) -> str:
    """Return the kind of a stripped cell value, or ``"null"``."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if lowered in _TRUE_TOKENS or lowered in _FALSE_TOKENS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, column_type: str) -> object:
    """Convert a value conforming to ``column_type`` into a comparable form."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() in _TRUE_TOKENS
    return value


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _column_type(kind_counts: Counter) -> str:
    if not kind_counts:
        return "string"
    if set(kind_counts) == {"int", "float"}:
        return "float"
    return max(TYPES, key=lambda kind: (kind_counts[kind], -TYPES.index(kind)))


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return _DEFAULT_DELIMITER


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with the 1-based line they start on.

    A record is blank when it is empty or a single whitespace-only field.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    for row in reader:
        if len(row) > 1 or (row and row[0].strip()):
            records.append((start, row))
        start = reader.line_num + 1
    return records


def _anomaly(kind: str, line: int, column: int | None, name: str | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "column_name": name, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect``, ``header_line`` (``None`` for empty input),
    ``row_count``, ``columns`` in header order and sorted ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text) if text.strip() else _DEFAULT_DELIMITER
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    width = len(header)
    anomalies = []

    first_seen: dict[str, int] = {}
    for index, name in enumerate(header, start=1):
        if name in first_seen:
            message = f"header {name!r} in column {index} repeats column {first_seen[name]}"
            anomalies.append(_anomaly("duplicate_header", header_line, index, name, message))
        else:
            first_seen[name] = index

    for line, row in rows:
        if len(row) != width:
            message = f"expected {width} fields, found {len(row)}"
            anomalies.append(_anomaly("ragged_row", line, None, None, message))

    columns = []
    for index, name in enumerate(header, start=1):
        cells = [
            (line, row[index - 1].strip() if index <= len(row) else "") for line, row in rows
        ]
        kinds = [(line, value, _classify(value)) for line, value in cells]
        present = [(line, value, kind) for line, value, kind in kinds if kind != "null"]
        column_type = _column_type(Counter(kind for _, _, kind in present))

        conforming = []
        for line, value, kind in present:
            if _conforms(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                message = f"value {value!r} is {kind}, expected {column_type}"
                anomalies.append(_anomaly("type_drift", line, index, name, message))

        null_count = len(rows) - len(present)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if rows and null_rate > high_null_threshold:
            message = f"null rate {null_rate} exceeds {high_null_threshold}"
            anomalies.append(_anomaly("high_null_column", header_line, index, name, message))

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )

    anomalies.sort(key=lambda a: (a["line"], a["column"] or 0, _KIND_ORDER[a["kind"]]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
