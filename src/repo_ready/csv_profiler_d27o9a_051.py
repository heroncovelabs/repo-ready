"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.

Dialect
-------
The delimiter is sniffed from the first lines of input among ``,``, ``;``,
tab and ``|``; when sniffing fails a comma is assumed.  An explicit
``delimiter`` argument skips sniffing.

Schema
------
The first non-blank record is the header.  Every cell is classified as one
of ``int``, ``float``, ``bool`` (``true``/``false``, case-insensitive),
``iso_date`` (``YYYY-MM-DD``) or ``string``.  Cells that are empty or spell
``null``, ``none``, ``na`` or ``n/a`` (case-insensitive) are nulls; cells a
short row does not supply are nulls too.  A column's type is the most common
type among its non-null cells, with ``int`` cells counted as ``float`` when
the column also holds floats; ties go to the earlier type in
:data:`TYPE_ORDER`.  A column without non-null cells is ``string``.

Each column reports its 1-based ``index``, ``name``, ``type``,
``null_count``, ``null_rate`` (rounded to 4 places), ``distinct_count`` (of
non-null raw values) and ``min``/``max`` over the cells matching the column
type (numbers for numeric columns, ISO strings for dates, ``None`` if empty).

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name already used by an earlier column (reported per repeat).
``high_null``
    A column whose null rate is at least ``null_threshold``.
``type_drift``
    A non-null cell whose type does not fit its column's type.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning lines are handled.  Column-level anomalies carry the header
line.  Columns appear in header order and anomalies are sorted by line, kind
and column index, so equal input always gives an identical report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPE_ORDER", "classify_value", "profile_csv"]

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_LINES = 20
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value):
    """Return the type name of a raw cell, or ``None`` if it is a null."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text):
    sample = "\n".join(text.splitlines()[:_SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text, delimiter):
    """Yield ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    start = 1
    for fields in reader:
        if fields:
            yield start, fields
        start = reader.line_num + 1


def _column_type(cell_types):
    counts = Counter(cell_types)
    if not counts:
        return "string"
    if counts["float"] and counts["int"]:
        counts["float"] += counts.pop("int")
    return max(TYPE_ORDER, key=lambda name: (counts[name], -TYPE_ORDER.index(name)))


def _fits(cell_type, column_type):
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _typed_value(text, column_type):
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _profile_column(index, name, cells, row_count):
    """Return ``(column_report, drift_cells)`` for one column.

    ``cells`` holds ``(line, raw_value)`` pairs, ``None`` for missing cells.
    """
    non_null = []
    for line, raw in cells:
        cell_type = None if raw is None else classify_value(raw)
        if cell_type is not None:
            non_null.append((line, raw.strip(), cell_type))
    null_count = row_count - len(non_null)
    column_type = _column_type(cell_type for _, _, cell_type in non_null)
    typed = [
        _typed_value(text, column_type)
        for _, text, cell_type in non_null
        if _fits(cell_type, column_type)
    ]
    report = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 4) if row_count else 0.0,
        "distinct_count": len({text for _, text, _ in non_null}),
        "min": min(typed) if typed else None,
        "max": max(typed) if typed else None,
    }
    drift = [
        (line, text, cell_type)
        for line, text, cell_type in non_null
        if not _fits(cell_type, column_type)
    ]
    return report, drift


def profile_csv(text, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report dict."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies = []

    seen = set()
    for index, name in enumerate(header, start=1):
        if name in seen:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "column": index,
                "name": name,
            })
        seen.add(name)

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "expected": width,
                "actual": len(fields),
            })

    columns = []
    for index, name in enumerate(header, start=1):
        cells = [
            (line, fields[index - 1] if index <= len(fields) else None)
            for line, fields in rows
        ]
        column, drift = _profile_column(index, name, cells, len(rows))
        columns.append(column)
        if rows and column["null_rate"] >= null_threshold:
            anomalies.append({
                "kind": "high_null",
                "line": header_line,
                "column": index,
                "name": name,
                "null_rate": column["null_rate"],
            })
        for line, value, cell_type in drift:
            anomalies.append({
                "kind": "type_drift",
                "line": line,
                "column": index,
                "name": name,
                "expected": column["type"],
                "actual": cell_type,
                "value": value,
            })

    anomalies.sort(key=lambda item: (item["line"], item["kind"], item.get("column", 0)))
    report.update(
        header_line=header_line,
        row_count=len(rows),
        columns=columns,
        anomalies=anomalies,
    )
    return report
