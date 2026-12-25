"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped.

Dialect
-------
When no ``delimiter`` is given it is sniffed from the text with
:class:`csv.Sniffer`, restricted to ``,`` ``;`` tab and ``|``; ``,`` is used
when sniffing fails.

Value kinds
-----------
Each cell is stripped of surrounding whitespace and classified, in order, as:

``null``
    empty, or one of ``null``, ``none``, ``na``, ``n/a`` (case-insensitive).
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive).
``int``
    optional sign followed by digits.
``float``
    decimal or exponent notation (``nan`` and ``inf`` are not numbers).
``iso_date``
    a valid calendar date written ``YYYY-MM-DD``.
``string``
    anything else.

Column profiles
---------------
A column's type is the most common non-null kind, where ``int`` values count
towards ``float`` when the column also holds floats.  Ties are broken towards
the more general kind (``string``, ``iso_date``, ``bool``, ``float``,
``int``).  A column with no non-null values is typed ``string``.  ``min`` and
``max`` cover the values matching the column type and are ``None`` when there
are none.  ``distinct_count`` counts distinct non-null stripped values and
``null_rate`` is ``null_count / row_count`` rounded to six places (``0.0``
for a header-only input).  Cells missing from short rows count as nulls.

Anomalies
---------
``ragged_row``
    a data row whose field count differs from the header's.
``duplicate_header``
    a header name used by more than one column (reported per repeat).
``high_null``
    a column whose ``null_rate`` exceeds ``high_null_threshold``.
``type_drift``
    a non-null cell whose kind does not match its column type.

Every anomaly has ``kind``, 1-based physical ``line`` (the line a record
starts on; header line for header and column anomalies), ``column`` (index
or ``None``) and ``message``.  Anomalies are sorted by line, column and kind;
columns are listed in header order.  The report only holds JSON types.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")

_NULLS = frozenset({"", "null", "none", "na", "n/a"})
_BOOLS = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"
# Most general first: used to break ties between equally common kinds.
_TIE_ORDER = ("string", "iso_date", "bool", "float", "int")


def _classify(value):
    """Return ``(kind, parsed)`` for a stripped cell value."""
    lowered = value.lower()
    if lowered in _NULLS:
        return "null", None
    if lowered in _BOOLS:
        return "bool", _BOOLS[lowered]
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        return "float", float(value)
    if _DATE_RE.fullmatch(value):
        try:
            return "iso_date", date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    return "string", value


def _matches(kind, column_type):
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds):
    counts = Counter(kind for kind in kinds if kind != "null")
    if not counts:
        return "string"
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    return max(_TIE_ORDER, key=lambda kind: (counts[kind], -_TIE_ORDER.index(kind)))


def _sniff_delimiter(text):
    try:
        return csv.Sniffer().sniff(text[:65536], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _records(text, delimiter):
    """Yield ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            return
        if any(field.strip() for field in fields):
            yield start, fields


def _anomaly(kind, line, column, message):
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(text, delimiter=None, high_null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report dict."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _records(text, delimiter)
    header_line, header = next(records, (None, []))
    names = [name.strip() for name in header]
    width = len(names)
    anomalies = []

    seen = {}
    for index, name in enumerate(names):
        if name in seen:
            anomalies.append(_anomaly(
                "duplicate_header", header_line, index,
                f"header {name!r} duplicates column {seen[name]}",
            ))
        else:
            seen[name] = index

    cells = [[] for _ in names]
    row_count = 0
    for line, fields in records:
        row_count += 1
        if len(fields) != width:
            anomalies.append(_anomaly(
                "ragged_row", line, None,
                f"expected {width} fields, found {len(fields)}",
            ))
        for index in range(width):
            value = fields[index].strip() if index < len(fields) else ""
            cells[index].append((line, value, *_classify(value)))

    columns = []
    for index, name in enumerate(names):
        column_type = _infer_type(kind for _, _, kind, _ in cells[index])
        null_count = sum(1 for _, _, kind, _ in cells[index] if kind == "null")
        typed = []
        for line, value, kind, parsed in cells[index]:
            if kind == "null":
                continue
            if _matches(kind, column_type):
                typed.append(float(parsed) if column_type == "float" else parsed)
            else:
                anomalies.append(_anomaly(
                    "type_drift", line, index,
                    f"value {value!r} is {kind}, column {name!r} is {column_type}",
                ))
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        if null_rate > high_null_threshold:
            anomalies.append(_anomaly(
                "high_null", header_line, index,
                f"column {name!r} null rate {null_rate} exceeds {high_null_threshold}",
            ))
        columns.append({
            "index": index,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value, kind, _ in cells[index] if kind != "null"}),
            "min": min(typed) if typed else None,
            "max": max(typed) if typed else None,
        })

    anomalies.sort(key=lambda a: (a["line"], -1 if a["column"] is None else a["column"], a["kind"]))
    return {
        "dialect": {"delimiter": delimiter},
        "row_count": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }
