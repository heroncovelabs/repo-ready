"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The delimiter is sniffed from
the text (``,``, ``;``, tab or ``|``) unless one is given, falling back to
``,``.  Blank lines are skipped; the first non-blank record is the header.

Values are stripped of surrounding whitespace before they are classified.  A
value is *null* when it is empty or one of ``na``, ``n/a``, ``null`` or
``none`` (case-insensitive); cells missing from short rows are null as well.
Every other value has exactly one kind:

``bool``
    ``true`` or ``false`` (case-insensitive).
``int``
    An optionally signed run of decimal digits.
``float``
    A finite decimal number with a fraction and/or an exponent.
``iso_date``
    A valid calendar date written as ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is the kind held by strictly more than half of its non-null
values, where ``int`` values count as ``float`` once any ``float`` is seen;
otherwise (and for all-null columns) it is ``string``.  ``min`` and ``max``
are computed over the values conforming to the column type, as numbers for
``int``/``float``, booleans for ``bool`` and strings otherwise.

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name already used by an earlier column.
``high_null``
    A column whose null rate is at least ``null_threshold``; reported on the
    header line with the lines of its null values in ``null_lines``.
``type_drift``
    A non-null value that does not conform to a non-``string`` column type.

Each anomaly carries ``kind``, the 1-based physical ``line`` where its record
starts, the ``column`` name (``None`` for whole-row anomalies) and a
``message``.  Columns appear in header order and anomalies are sorted by
line, column position and kind, so reports are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["NULL_TOKENS", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = ("ragged_row", "duplicate_header", "high_null", "type_drift")


def _classify(value):
    """Return the kind of a stripped, non-null value."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value, column_type):
    """Return the comparable form of a value conforming to ``column_type``."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _conforms(kind, column_type):
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds):
    """Return the column type for the kinds of its non-null values."""
    counts = {}
    widen = "float" in kinds
    for kind in kinds:
        if widen and kind == "int":
            kind = "float"
        counts[kind] = counts.get(kind, 0) + 1
    for kind, count in counts.items():
        if count * 2 > len(kinds):
            return kind
    return "string"


def _sniff_delimiter(text):
    try:
        return csv.Sniffer().sniff(text, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text, delimiter):
    """Yield ``(line, fields)`` for each non-blank record of ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    while True:
        line = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            return
        if fields:
            yield line, fields


def _anomaly(kind, line, column, message):
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` overrides sniffing.  Columns with a null rate of at least
    ``null_threshold`` (a fraction in ``[0, 1]``) are reported as
    ``high_null``; columns of a header-only file are never reported.
    """
    if not 0 <= null_threshold <= 1:
        raise ValueError("null_threshold must be between 0 and 1")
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
    first = next(records, None)
    if first is None:
        return report
    header_line, header = first
    names = [name.strip() for name in header]
    width = len(names)
    anomalies = []  # (line, column index, anomaly)

    first_index = {}
    for index, name in enumerate(names):
        if name in first_index:
            message = (
                f"header {name!r} in column {index + 1} duplicates "
                f"column {first_index[name] + 1}"
            )
            anomalies.append(
                (header_line, index, _anomaly("duplicate_header", header_line, name, message))
            )
        else:
            first_index[name] = index

    # Per column: list of (line, stripped value, kind or None for null).
    cells = [[] for _ in names]
    row_count = 0
    for line, fields in records:
        row_count += 1
        if len(fields) != width:
            message = f"row has {len(fields)} fields, header has {width}"
            anomalies.append((line, -1, _anomaly("ragged_row", line, None, message)))
        for index in range(width):
            value = fields[index].strip() if index < len(fields) else ""
            kind = None if value.lower() in NULL_TOKENS else _classify(value)
            cells[index].append((line, value, kind))

    columns = []
    for index, (name, column_cells) in enumerate(zip(names, cells)):
        present = [(line, value, kind) for line, value, kind in column_cells if kind]
        null_lines = [line for line, _, kind in column_cells if kind is None]
        column_type = _infer_type([kind for _, _, kind in present])
        conforming = []
        for line, value, kind in present:
            if column_type == "string" or _conforms(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                message = f"value {value!r} is {kind}, column type is {column_type}"
                anomalies.append((line, index, _anomaly("type_drift", line, name, message)))
        null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
        if row_count and null_rate >= null_threshold:
            entry = _anomaly(
                "high_null", header_line, name, f"column is {null_rate:.1%} null"
            )
            entry["null_lines"] = null_lines
            anomalies.append((header_line, index, entry))
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )

    anomalies.sort(key=lambda item: (item[0], item[1], _KIND_ORDER.index(item[2]["kind"])))
    report["header_line"] = header_line
    report["row_count"] = row_count
    report["columns"] = columns
    report["anomalies"] = [entry for _, _, entry in anomalies]
    return report
