"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.

Dialect
-------
Unless ``delimiter`` is given, :class:`csv.Sniffer` picks one of ``,``,
``;``, tab or ``|`` from the start of the text, falling back to ``,``.

Schema
------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or matches one of ``null_tokens`` (case-insensitive); cells missing
from short rows are null too.  Every other cell is classified as:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     a finite decimal number with a fraction and/or exponent
``iso_date``  a valid calendar date written as ``YYYY-MM-DD``
``string``    anything else

A column's type is the kind held by most of its non-null cells, where
``int`` and ``float`` cells count together as one numeric kind (``float``
if any float cell is present, else ``int``).  Ties are broken in the order
``int``/``float``, ``bool``, ``iso_date``, ``string``.  A column without
non-null cells is typed ``string``.

``min`` and ``max`` are computed over cells compatible with the column
type: numbers for numeric columns, booleans for ``bool``, ISO strings for
``iso_date`` (which order chronologically) and plain strings otherwise.
``distinct_count`` counts distinct non-null cell values.

Anomalies
---------
``duplicate_header``
    A header name repeats an earlier one; reported once per repeat.
``ragged_row``
    A data row has a different number of fields than the header.  Extra
    fields are ignored for profiling.
``type_drift``
    A non-null cell is not compatible with its column type.  ``int`` cells
    are compatible with ``float`` columns and every cell is compatible with
    a ``string`` column.
``high_null``
    A column's null rate is at least ``null_threshold``; ``line`` is
    ``None`` as the issue concerns the whole column.

Lines are 1-based physical line numbers in the input (a record spanning
several lines reports the line it starts on); columns are 1-based.  The
report contains only dicts, lists, strings, numbers, booleans and ``None``,
columns appear in header order and anomalies are sorted by line, column
and kind, so the output is deterministic and JSON-serializable.
"""

import csv
import datetime
import io
import math
import re
from collections import Counter

DEFAULT_NULL_TOKENS = ("", "na", "n/a", "null", "none")
SNIFF_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_CHARS = 65536

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

# Candidate column types in tie-breaking order.
_TYPE_ORDER = ("numeric", "bool", "iso_date", "string")


def classify_value(value):
    """Return the kind of a stripped, non-null cell value."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _is_compatible(kind, column_type):
    if column_type == "string" or kind == column_type:
        return True
    return kind == "int" and column_type == "float"


def _convert(value, column_type):
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _infer_type(kinds):
    counts = Counter(kinds)
    numeric_type = "float" if counts["float"] else "int"
    totals = {
        "numeric": counts["int"] + counts["float"],
        "bool": counts["bool"],
        "iso_date": counts["iso_date"],
        "string": counts["string"],
    }
    best = max(_TYPE_ORDER, key=lambda name: (totals[name], -_TYPE_ORDER.index(name)))
    if totals[best] == 0:
        return "string"
    return numeric_type if best == "numeric" else best


def _detect_delimiter(text):
    try:
        dialect = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_CHARS], delimiters=SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text, delimiter):
    """Yield ``(line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    next_line = 1
    for fields in reader:
        line = next_line
        next_line = reader.line_num + 1
        if fields:
            yield line, fields


def profile_csv(text, *, delimiter=None, null_tokens=DEFAULT_NULL_TOKENS, null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report dict."""
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    nulls = {token.strip().lower() for token in null_tokens}
    records = list(_read_records(text, delimiter))
    anomalies = []

    if records:
        header_line, raw_header = records[0]
        header = [name.strip() for name in raw_header]
        rows = records[1:]
    else:
        header_line, header, rows = None, [], []

    seen = set()
    for index, name in enumerate(header, start=1):
        if name in seen:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "column": index,
                "name": name,
                "message": f"header name {name!r} is repeated",
            })
        seen.add(name)

    width = len(header)
    # cells[i] holds (line, value or None for null) for column i.
    cells = [[] for _ in header]
    for line, fields in rows:
        if len(fields) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "column": None,
                "expected": width,
                "actual": len(fields),
                "message": f"expected {width} fields, found {len(fields)}",
            })
        for index in range(width):
            value = fields[index].strip() if index < len(fields) else ""
            cells[index].append((line, None if value.lower() in nulls else value))

    row_count = len(rows)
    columns = []
    for index, name in enumerate(header):
        column_number = index + 1
        present = [(line, value, classify_value(value)) for line, value in cells[index] if value is not None]
        column_type = _infer_type(kind for _, _, kind in present)
        compatible = []
        for line, value, kind in present:
            if _is_compatible(kind, column_type):
                compatible.append(_convert(value, column_type))
            else:
                anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "column": column_number,
                    "name": name,
                    "expected": column_type,
                    "actual": kind,
                    "value": value,
                    "message": f"expected {column_type}, found {kind} {value!r}",
                })
        null_count = row_count - len(present)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        if row_count and null_rate >= null_threshold:
            anomalies.append({
                "kind": "high_null",
                "line": None,
                "column": column_number,
                "name": name,
                "null_rate": null_rate,
                "message": f"null rate {null_rate} reaches threshold {null_threshold}",
            })
        columns.append({
            "index": column_number,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value, _ in present}),
            "min": min(compatible) if compatible else None,
            "max": max(compatible) if compatible else None,
        })

    anomalies.sort(key=lambda item: (
        item["line"] is None,
        item["line"] or 0,
        item["column"] or 0,
        item["kind"],
    ))
    return {
        "dialect": {"delimiter": delimiter, "header_line": header_line},
        "row_count": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }
