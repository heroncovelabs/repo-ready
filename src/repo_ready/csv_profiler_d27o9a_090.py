"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; blank lines are skipped but still counted for line numbers.

Dialect
-------
When no delimiter is given, :class:`csv.Sniffer` chooses one of ``,``, ``;``,
tab or ``|``; if it cannot decide, ``,`` is used.  The quote character is
always ``"``.

Values
------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``NA``, ``N/A``, ``NULL``, ``None`` or ``NaN``
(case-insensitive).  Every non-null cell is classified as the first of:

``bool``      ``true``, ``false``, ``yes`` or ``no`` (case-insensitive)
``int``       optional sign followed by digits
``float``     decimal or exponent notation (``1.5``, ``.5``, ``1e3``)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

A column whose non-null cells are all ``int`` or ``float`` is ``float`` if
any cell is ``float``.  Otherwise the column type is its most common cell
type, ties broken in the order above.  A column without non-null cells has
type ``None``.  ``min`` and ``max`` are computed over the cells that match
the column type (numbers, booleans, or ISO strings for dates and strings).

Anomalies
---------
``duplicate_header``  a header name used by more than one column
``ragged_row``        a record whose field count differs from the header
``high_null``         a column whose null rate exceeds ``null_threshold``
``type_drift``        a non-null cell whose type does not fit its column

Short ragged rows count their missing cells as null; extra cells are ignored.
Every anomaly carries the 1-based ``line`` where its record starts (the
header line for ``duplicate_header`` and ``high_null``) and the 1-based
``column`` position, or ``None`` for whole-row anomalies.  Columns are listed
in header order and anomalies are sorted by line, column and kind.
"""

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["infer_type", "profile_csv"]

TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")
CANDIDATE_DELIMITERS = ",;\t|"
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none", "nan"})
BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def infer_type(value: str) -> str | None:
    """Return the type name of a single cell, or ``None`` if it is null."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(counts: Counter) -> str | None:
    if not counts:
        return None
    if set(counts) <= {"int", "float"}:
        return "float" if "float" in counts else "int"
    return max(TYPE_ORDER, key=lambda name: (counts[name], -TYPE_ORDER.index(name)))


def _fits(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type, column_type) == ("int", "float")


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return BOOL_VALUES[text.lower()]
    return text


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:8192], delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    next_line = 1
    for fields in reader:
        if fields:
            records.append((next_line, fields))
        next_line = reader.line_num + 1
    return records


def _anomaly(kind: str, line: int, column: int | None, name: str | None, message: str, **extra: Any) -> dict:
    return {"kind": kind, "line": line, "column": column, "name": name, "message": message, **extra}


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _read_records(text, delimiter)
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies = []

    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(position)
    for name, positions in positions_by_name.items():
        for position in positions[1:]:
            anomalies.append(_anomaly(
                "duplicate_header", header_line, position, name,
                f"header {name!r} repeats column {positions[0]}",
                first_column=positions[0],
            ))

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(_anomaly(
                "ragged_row", line, None, None,
                f"expected {width} fields, found {len(fields)}",
                expected=width, actual=len(fields),
            ))

    columns = []
    for index, name in enumerate(header):
        position = index + 1
        cells = [(line, fields[index].strip() if index < len(fields) else "") for line, fields in rows]
        typed = [(line, text, infer_type(text)) for line, text in cells]
        non_null = [(line, text, cell_type) for line, text, cell_type in typed if cell_type is not None]
        column_type = _column_type(Counter(cell_type for _, _, cell_type in non_null))

        values = []
        for line, text, cell_type in non_null:
            if _fits(cell_type, column_type):
                values.append(_convert(text, column_type))
            else:
                anomalies.append(_anomaly(
                    "type_drift", line, position, name,
                    f"value {text!r} is {cell_type}, column is {column_type}",
                    value=text, expected=column_type, actual=cell_type,
                ))

        null_count = len(cells) - len(non_null)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0
        if null_rate > null_threshold:
            anomalies.append(_anomaly(
                "high_null", header_line, position, name,
                f"null rate {null_rate} exceeds {null_threshold}",
                null_rate=null_rate,
            ))

        columns.append({
            "position": position,
            "name": name,
            "type": column_type,
            "count": len(cells),
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({text for _, text, _ in non_null}),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        })

    anomalies.sort(key=lambda item: (item["line"], item["column"] or 0, item["kind"]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
