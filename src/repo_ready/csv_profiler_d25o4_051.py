"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; blank lines are ignored.  When no delimiter is given it is sniffed
from ``,``, ``;``, tab and ``|`` and falls back to ``,``.

Value types
-----------
Every non-null cell (compared after stripping whitespace) is classified as
``bool`` (``true``/``false``, case-insensitive), ``int``, ``float`` (decimal
or exponent notation, finite), ``iso_date`` (a valid ``YYYY-MM-DD`` calendar
date) or ``string``.  Empty cells and the tokens ``na``, ``n/a``, ``null`` and
``none`` (case-insensitive) are null; cells missing from short rows are null
too, and cells beyond the header width are ignored.

A column's type is its most common value type, with ``int`` counted as
``float`` when the column also holds floats; ties go to the earlier type in
:data:`TYPES`.  A column without non-null values is ``string``.  ``min`` and
``max`` cover the values that fit the column type (numbers, dates as ISO
strings, booleans, or strings in code-point order) and are ``None`` when there
are none.

Anomalies
---------
``duplicate_header``
    A header name appears more than once; reported once per name with every
    0-based column index holding it.
``ragged_row``
    A record whose field count differs from the header width.
``type_drift``
    A non-null cell whose value does not fit its column type.  ``int`` fits
    ``float`` and anything fits ``string``.
``high_null``
    A column whose null rate exceeds ``null_threshold``; lists the line of
    every null cell.

Line numbers are 1-based physical lines in the input; a record spanning
several lines (quoted newlines) is reported at the line where it starts.
Columns appear in header order and anomalies are sorted by kind (in the order
above), line and column index, so equal input always yields an equal report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_ANOMALY_ORDER = ("duplicate_header", "ragged_row", "type_drift", "high_null")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value):
    """Return the type name of a stripped cell value, or ``None`` if null."""
    if value.lower() in NULL_TOKENS:
        return None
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


def _fits(value_type, column_type):
    return value_type == column_type or column_type == "string" or (
        value_type == "int" and column_type == "float"
    )


def _convert(value, column_type):
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _infer_type(counts):
    counts = Counter(counts)
    if not counts:
        return "string"
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    return min(counts, key=lambda t: (-counts[t], TYPES.index(t)))


def _sniff_delimiter(text):
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text, delimiter):
    """Yield ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    previous_end = 0
    for row in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if row and any(field.strip() for field in row):
            yield start, row


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a deterministic report dict.

    The report has ``dialect``, ``header``, ``row_count``, ``columns`` (one
    dict per header column, in order) and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    first = next(records, None)
    if first is None:
        return report
    header_line, header = first
    header = [name.strip() for name in header]
    width = len(header)
    anomalies = []

    positions = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "indices": indices}
            )

    cells = [[] for _ in header]  # per column: (line, stripped value, type)
    row_count = 0
    for line, row in records:
        row_count += 1
        if len(row) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            cells[index].append((line, value, classify_value(value)))

    columns = []
    for index, name in enumerate(header):
        column_cells = cells[index]
        column_type = _infer_type(t for _, _, t in column_cells if t is not None)
        null_lines = [line for line, _, t in column_cells if t is None]
        fitting = []
        for line, value, value_type in column_cells:
            if value_type is None:
                continue
            if _fits(value_type, column_type):
                fitting.append(_convert(value, column_type))
            else:
                anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "index": index,
                    "expected": column_type,
                    "actual": value_type,
                    "value": value,
                })
        null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
        if row_count and null_rate > null_threshold:
            anomalies.append({
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "index": index,
                "null_rate": null_rate,
                "lines": null_lines,
            })
        columns.append({
            "index": index,
            "name": name,
            "type": column_type,
            "null_count": len(null_lines),
            "null_rate": null_rate,
            "distinct_count": len({v for _, v, t in column_cells if t is not None}),
            "min": min(fitting) if fitting else None,
            "max": max(fitting) if fitting else None,
        })

    anomalies.sort(
        key=lambda a: (_ANOMALY_ORDER.index(a["kind"]), a["line"], a.get("index", -1))
    )
    report.update(header=header, row_count=row_count, columns=columns, anomalies=anomalies)
    return report
