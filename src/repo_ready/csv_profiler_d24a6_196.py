"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are skipped but still counted, so every reported line
number is the exact 1-based physical line on which a record starts (quoted
fields may span several lines).

Each non-null cell is classified as exactly one of ``int``, ``float``,
``bool`` (``true``/``false``/``yes``/``no``), ``iso_date`` (``YYYY-MM-DD``)
or ``string``.  Cells that are empty or hold a null token (``na``, ``n/a``,
``nan``, ``null``, ``none``; case-insensitive) count as null, as do cells
missing from short rows.  A column's type is its most common kind, where
``int`` cells count towards ``float`` once any ``float`` cell is present.
Ties are broken by the order of :data:`TYPES`.

Anomalies
---------
``duplicate_header``
    A header name (after stripping whitespace) repeats an earlier one.
``high_null``
    A column's null rate reaches ``null_threshold``.
``ragged_row``
    A data row has a different number of fields than the header.
``type_drift``
    A non-null cell does not match its column's inferred type.

Column-level anomalies (``duplicate_header`` and ``high_null``) report the
header line.  Anomalies are sorted by line, then column order, then kind.

Only the standard library is used and the report is plain JSON-serializable
data, so equal input always yields an identical report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
CANDIDATE_DELIMITERS = ",;\t|"

_BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ANOMALY_ORDER = ("duplicate_header", "high_null", "ragged_row", "type_drift")


def classify_value(value):
    """Return the kind of a stripped cell value, or ``None`` if it is null."""
    if value.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value, kind):
    """Convert a cell matching ``kind`` to a comparable JSON-native value."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return _BOOL_VALUES[value.lower()]
    return value


def _infer_type(kinds):
    """Pick a column type from an iterable of non-null cell kinds."""
    counts = Counter(kinds)
    if not counts:
        return "string"
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _matches(kind, column_type):
    return kind == column_type or (kind == "int" and column_type == "float")


def _sniff_delimiter(text):
    sample = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text, delimiter):
    """Yield ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    consumed = 0
    for row in reader:
        start, consumed = consumed + 1, reader.line_num
        if row:
            yield start, [field.strip() for field in row]


def _anomaly(kind, line, column, message):
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` defaults to the one sniffed from the first lines among
    ``,``, ``;``, tab and ``|`` (falling back to ``,``).  A column is flagged
    ``high_null`` when it has data rows and its null rate is at least
    ``null_threshold``.
    """
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _read_records(text, delimiter)
    try:
        header_line, header = next(records)
    except StopIteration:
        return report

    anomalies = []
    seen = set()
    for index, name in enumerate(header):
        if name in seen:
            anomalies.append(
                (index, _anomaly("duplicate_header", header_line, name, f"header {name!r} is repeated"))
            )
        seen.add(name)

    width = len(header)
    cells = [[] for _ in header]
    row_count = 0
    for line, row in records:
        row_count += 1
        if len(row) != width:
            anomalies.append(
                (-1, _anomaly("ragged_row", line, None, f"expected {width} fields, got {len(row)}"))
            )
        for index in range(width):
            value = row[index] if index < len(row) else ""
            cells[index].append((line, value, classify_value(value)))

    columns = []
    for index, name in enumerate(header):
        present = [(line, value, kind) for line, value, kind in cells[index] if kind is not None]
        column_type = _infer_type(kind for _, _, kind in present)
        null_count = row_count - len(present)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        bounds = [_convert(value, column_type) for _, value, kind in present if _matches(kind, column_type)]
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if row_count and null_rate >= null_threshold:
            anomalies.append(
                (index, _anomaly("high_null", header_line, name, f"null rate {null_rate} >= {null_threshold}"))
            )
        for line, value, kind in present:
            if not _matches(kind, column_type):
                anomalies.append(
                    (index, _anomaly("type_drift", line, name, f"{value!r} is {kind}, expected {column_type}"))
                )

    anomalies.sort(key=lambda item: (item[1]["line"], item[0], _ANOMALY_ORDER.index(item[1]["kind"])))
    report.update(
        header_line=header_line,
        row_count=row_count,
        columns=columns,
        anomalies=[anomaly for _, anomaly in anomalies],
    )
    return report
