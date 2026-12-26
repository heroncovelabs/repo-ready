"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The delimiter is sniffed from ``,``, ``;``, tab and ``|``
(falling back to ``,``) unless one is given explicitly.  The first non-blank
record is the header; blank lines are skipped everywhere.

Value types
-----------
Each cell is stripped and classified as one of:

``null``
    Empty, or one of ``na``, ``n/a``, ``null``, ``none``, ``nan``
    (case-insensitive).  Cells missing from short rows are also null.
``bool``
    ``true`` or ``false`` (case-insensitive).
``int``
    Optional sign followed by decimal digits.
``float``
    A finite decimal number with a fraction and/or exponent.
``iso_date``
    A valid calendar date written as ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is its most frequent non-null value type, where ``int``
values count towards ``float`` when the column also holds floats.  Ties are
broken in the order ``int``, ``float``, ``bool``, ``iso_date``, ``string``;
a column with no non-null values is ``string``.  ``min`` and ``max`` are
computed over the values that conform to the column type (``iso_date``
bounds are ISO strings) and are ``None`` when there are none.
``distinct_count`` counts distinct non-null stripped cell texts.

Anomalies
---------
``ragged_row``
    A record whose field count differs from the header's.
``duplicate_header``
    A header name (after stripping) that already appeared earlier.
``high_null``
    A column whose null rate exceeds ``high_null_threshold``.
``type_drift``
    A non-null cell whose type does not conform to its column's type.

Every anomaly is a dict with ``kind``, 1-based physical ``line`` (the line a
record starts on), ``column`` index (``None`` for row-level anomalies) and
``message``.  Column-level anomalies point at the header line.  Anomalies are
sorted by line, column and kind, and columns are listed in header order, so
the report is deterministic and JSON-serializable.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPE_ORDER", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none", "nan"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value):
    """Return ``(type, parsed value)`` for a stripped cell."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return "null", None
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        number = float(value)
        if number not in (float("inf"), float("-inf")):
            return "float", number
    if _DATE_RE.fullmatch(value):
        try:
            return "iso_date", date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    return "string", value


def _conforms(value_type, column_type):
    return value_type == column_type or (value_type, column_type) == ("int", "float")


def _column_type(type_counts):
    counts = dict(type_counts)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    return max(TYPE_ORDER, key=lambda name: (counts.get(name, 0), -TYPE_ORDER.index(name)))


def _sniff_delimiter(text):
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _records(text, delimiter):
    """Yield ``(start line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    next_line = 1
    for row in reader:
        start = next_line
        next_line = reader.line_num + 1
        if row:
            yield start, row


def _anomaly(kind, line, column, message):
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(text, *, delimiter=None, high_null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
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

    for line, row in rows:
        if len(row) != width:
            anomalies.append(_anomaly(
                "ragged_row", line, None,
                f"expected {width} fields, found {len(row)}",
            ))

    columns = []
    for index, name in enumerate(names):
        cells = []
        for line, row in rows:
            raw = row[index].strip() if index < len(row) else ""
            value_type, value = _classify(raw)
            if value_type != "null":
                cells.append((line, raw, value_type, value))
        type_counts = Counter(value_type for _, _, value_type, _ in cells)
        column_type = _column_type(type_counts)
        null_count = len(rows) - len(cells)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0

        conforming = []
        for line, _, value_type, value in cells:
            if _conforms(value_type, column_type):
                conforming.append(float(value) if column_type == "float" else value)
            else:
                anomalies.append(_anomaly(
                    "type_drift", line, index,
                    f"column {name!r} expects {column_type}, found {value_type}",
                ))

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
            "distinct_count": len({raw for _, raw, _, _ in cells}),
            "min": min(conforming) if conforming else None,
            "max": max(conforming) if conforming else None,
            "type_counts": {t: type_counts[t] for t in TYPE_ORDER if type_counts[t]},
        })

    kind_rank = {"duplicate_header": 0, "high_null": 1, "ragged_row": 2, "type_drift": 3}
    anomalies.sort(key=lambda a: (a["line"], -1 if a["column"] is None else a["column"], kind_rank[a["kind"]]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
