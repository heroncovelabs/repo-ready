"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module.  The delimiter is sniffed from ``,``, ``;``, tab and ``|`` (falling
back to ``,``) unless one is given.  Blank lines are skipped; the first
non-blank record is the header and every later record is a data row.

Cell values are stripped and classified in this order:

``null``
    Empty, or one of ``NA``, ``N/A``, ``null`` and ``none`` (any case).
``int``
    An optional sign followed by digits.
``float``
    A finite decimal or exponent number such as ``1.5``, ``.5`` or ``2e3``.
``bool``
    ``true`` or ``false`` (any case).
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is the most common type among its non-null cells, counting
``int`` cells as ``float`` when the column holds any float; ties go to the
type listed first above, and a column with no values is ``string``.
``null_rate`` is the share of rows whose cell is null (missing cells of short
rows count as null), ``distinct_count`` counts distinct non-null parsed
values, and ``min``/``max`` are taken over the cells matching the column type
(dates as ISO strings, ``None`` when there are none).

Anomalies
---------
``duplicate_header``
    A header name (after stripping) appears more than once.
``ragged_row``
    A data row has a different number of fields than the header.
``type_drift``
    A non-null cell whose type does not match its column type.
``high_null``
    A column whose ``null_rate`` exceeds ``max_null_rate``; ``line`` is
    ``None`` because the issue concerns the whole column.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines are accounted for.  Columns keep header order,
anomalies are sorted by line, column position and kind, and the report holds
only JSON-serializable values.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPE_ORDER", "classify_value", "profile_csv"]

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_DELIMITERS = ",;\t|"
_SNIFF_CHARS = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value):
    """Return ``(type, parsed)`` for a cell, or ``(None, None)`` if it is null."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None, None
    if _INT_RE.fullmatch(text):
        return "int", int(text)
    if _FLOAT_RE.fullmatch(text):
        number = float(text)
        if math.isfinite(number):
            return "float", number
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _DATE_RE.fullmatch(text):
        try:
            return "iso_date", date.fromisoformat(text).isoformat()
        except ValueError:
            pass
    return "string", text


def _sniff_delimiter(text):
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_CHARS], delimiters=_DELIMITERS).delimiter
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


def _column_type(cells):
    counts = Counter(vtype for _, vtype, _ in cells)
    if not counts:
        return "string"
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return min(TYPE_ORDER, key=lambda vtype: (-counts[vtype], TYPE_ORDER.index(vtype)))


def _anomaly(kind, line, column, message):
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(text, *, delimiter=None, max_null_rate=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report dict."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _read_records(text, delimiter)
    header = next(records, None)
    if header is None:
        return report
    header_line, header_fields = header
    names = [name.strip() for name in header_fields]
    width = len(names)
    keyed = []  # (sort key, anomaly)

    positions = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            columns = ", ".join(str(index + 1) for index in indexes)
            message = f"header {name!r} appears at columns {columns}"
            keyed.append(
                ((header_line, indexes[1], "duplicate_header"),
                 _anomaly("duplicate_header", header_line, name, message))
            )

    cells = [[] for _ in names]  # per column: (line, type, parsed)
    nulls = [0] * width
    row_count = 0
    for line, fields in records:
        row_count += 1
        if len(fields) != width:
            message = f"expected {width} fields, found {len(fields)}"
            keyed.append(((line, -1, "ragged_row"), _anomaly("ragged_row", line, None, message)))
        for index in range(width):
            vtype, parsed = classify_value(fields[index] if index < len(fields) else "")
            if vtype is None:
                nulls[index] += 1
            else:
                cells[index].append((line, vtype, parsed))

    columns = []
    for index, name in enumerate(names):
        ctype = _column_type(cells[index])
        bounds = []
        for line, vtype, parsed in cells[index]:
            if vtype == ctype:
                bounds.append(parsed)
            elif ctype == "float" and vtype == "int":
                bounds.append(float(parsed))
            else:
                message = f"column {name!r} expects {ctype}, found {vtype}"
                keyed.append(((line, index, "type_drift"), _anomaly("type_drift", line, name, message)))
        null_rate = round(nulls[index] / row_count, 6) if row_count else 0.0
        if row_count and null_rate > max_null_rate:
            message = f"column {name!r} null rate {null_rate} exceeds {max_null_rate}"
            keyed.append(((0, index, "high_null"), _anomaly("high_null", None, name, message)))
        columns.append({
            "position": index + 1,
            "name": name,
            "type": ctype,
            "null_count": nulls[index],
            "null_rate": null_rate,
            "distinct_count": len({(vtype, parsed) for _, vtype, parsed in cells[index]}),
            "min": min(bounds) if bounds else None,
            "max": max(bounds) if bounds else None,
        })

    keyed.sort(key=lambda item: item[0])
    report.update(
        header_line=header_line,
        row_count=row_count,
        columns=columns,
        anomalies=[anomaly for _, anomaly in keyed],
    )
    return report
