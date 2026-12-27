"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The delimiter is sniffed from ``,``, ``;``, tab and ``|``
(falling back to ``,``) unless one is given explicitly.  Blank lines are
ignored; the first non-blank record is the header.

Column profiles
---------------
Each cell is stripped of surrounding whitespace and classified as one of
``int``, ``float``, ``bool`` (``true``/``false``, case-insensitive),
``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or ``string``.  Empty
cells are nulls.  A column's type is its most common kind among non-null
cells, where ``int`` cells count towards ``float`` when both are present;
ties are broken in the order listed above.  A column without non-null cells
is typed ``string``.

Every profile reports ``null_rate`` (rounded to 6 places), ``distinct_count``
of non-null values and ``min``/``max`` over the cells that conform to the
column type (numbers, booleans, ISO date strings or lexicographic strings).
Statistics only cover rows whose width matches the header.

Anomalies
---------
``duplicate_header``
    A header name appears more than once; reported once per name with every
    0-based column index that holds it.
``ragged_row``
    A record has a different number of fields than the header.
``type_drift``
    A non-null cell does not conform to its column type.
``high_null``
    A column's null rate is at least ``null_threshold``.

Line numbers are 1-based physical lines; a record spanning several lines
(quoted newlines) is reported at the line where it starts.  Anomalies are
sorted by line, then column index, then kind; ``high_null`` anomalies have no
line and come last in column order.  The report contains only dicts, lists,
strings, numbers, booleans and ``None``, so it serialises to JSON directly.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["TYPE_ORDER", "profile_csv"]

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 8192
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _sniff_delimiter(text):
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _classify(value):
    """Return ``(kind, parsed)`` for a stripped, non-empty cell value."""
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        return "float", float(value)
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return "iso_date", value
    return "string", value


def _conforms(kind, column_type):
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds):
    counts = Counter(kinds)
    if not counts:
        return "string"
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")
    return max(counts, key=lambda kind: (counts[kind], -TYPE_ORDER.index(kind)))


def _read_records(text, delimiter):
    """Yield ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    last_line = 0
    for fields in reader:
        start_line = last_line + 1
        last_line = reader.line_num
        if fields:
            yield start_line, fields


def _profile_column(index, name, cells, row_count):
    """Profile one column from its ``(line, raw_value)`` cells."""
    classified = []
    for line, raw in cells:
        value = raw.strip()
        if value:
            kind, parsed = _classify(value)
            classified.append((line, value, kind, parsed))
    column_type = _infer_type(kind for _, _, kind, _ in classified)
    bounds = []
    drift = []
    for line, value, kind, parsed in classified:
        if _conforms(kind, column_type):
            bounds.append(float(parsed) if column_type == "float" else parsed)
        else:
            drift.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "index": index,
                    "expected": column_type,
                    "actual": kind,
                    "value": value,
                }
            )
    null_count = row_count - len(classified)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _, _ in classified}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return profile, drift


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Return a deterministic, JSON-serialisable profile report for ``text``.

    The report has ``dialect``, ``header``, ``row_count`` (all data records),
    ``profiled_row_count`` (records matching the header width), ``columns``
    in header order and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "profiled_row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    first = next(records, None)
    if first is None:
        return report
    header_line, header = first
    width = len(header)
    anomalies = []

    positions = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "index": indexes[0],
                    "indexes": indexes,
                }
            )

    row_count = 0
    rows = []
    for line, fields in records:
        row_count += 1
        if len(fields) == width:
            rows.append((line, fields))
        else:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(fields),
                }
            )

    columns = []
    high_null = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in rows]
        profile, drift = _profile_column(index, name, cells, len(rows))
        columns.append(profile)
        anomalies.extend(drift)
        if rows and profile["null_rate"] >= null_threshold:
            high_null.append(
                {
                    "kind": "high_null",
                    "column": name,
                    "index": index,
                    "null_rate": profile["null_rate"],
                }
            )

    anomalies.sort(key=lambda item: (item["line"], item.get("index", -1), item["kind"]))
    report.update(
        header=header,
        row_count=row_count,
        profiled_row_count=len(rows),
        columns=columns,
        anomalies=anomalies + high_null,
    )
    return report
