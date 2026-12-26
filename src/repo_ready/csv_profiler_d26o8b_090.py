"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank lines are skipped but still count towards line numbers.

Dialect
-------
The delimiter (one of ``, ; TAB |``) and quote character are detected with
:class:`csv.Sniffer` unless ``delimiter`` is given; when sniffing fails the
default is ``,`` and ``"``.

Value types
-----------
Each cell is stripped of surrounding whitespace and classified as:

``null``      empty, ``null``, ``none``, ``na`` or ``n/a`` (case-insensitive)
``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     a finite decimal or exponent number such as ``1.5`` or ``2e3``
``iso_date``  a valid calendar date written as ``YYYY-MM-DD``
``string``    anything else

A column's type is the most common non-null value type, where ``int`` values
count as ``float`` once the column holds any float.  Ties go to the type that
comes first in :data:`TYPES`.  A column with no non-null values is
``string``.  Values whose type is not compatible with the column type (an
``int`` is compatible with a ``float`` column) are reported as type drift and
excluded from ``min``/``max``.

Column statistics
-----------------
``null_rate`` is nulls divided by data rows, rounded to 6 places (``0.0`` with
no rows); cells missing from short rows count as nulls.  ``distinct_count``
counts distinct non-null stripped values.  ``min``/``max`` are numbers for
numeric columns, booleans for ``bool``, and strings for ``iso_date`` and
``string`` columns; both are ``None`` when there is no compatible value.

Anomalies
---------
``ragged_rows``        data rows whose field count differs from the header
``duplicate_headers``  header names (after stripping) used more than once
``high_null_columns``  columns whose ``null_rate`` is at least the threshold
``type_drift``         cells whose type is incompatible with the column type

All line numbers are 1-based physical lines in the input; a record spanning
several lines is reported at its first line.  Columns appear in header order
and anomalies are sorted by line, then column.  The report holds only
JSON-serializable values and is fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str | None:
    """Return the type name of a stripped cell value, or ``None`` for null."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, column_type: str) -> int | float | bool | str:
    """Convert a compatible stripped value to its comparable Python form."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _is_compatible(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _infer_column_type(type_counts: dict[str, int]) -> str:
    counts = dict(type_counts)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(counts, key=lambda name: (counts[name], -TYPES.index(name)))


def _detect_dialect(text: str, delimiter: str | None) -> tuple[str, str]:
    if delimiter is not None:
        return delimiter, '"'
    try:
        sniffed = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return sniffed.delimiter, sniffed.quotechar or '"'


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    records = []
    previous_line = 0
    for fields in reader:
        if fields:
            records.append((previous_line + 1, fields))
        previous_line = reader.line_num
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    detected_delimiter, quotechar = _detect_dialect(text, delimiter)
    records = _read_records(text, detected_delimiter, quotechar)
    header_line, header = records[0] if records else (None, [])
    names = [name.strip() for name in header]
    rows = records[1:]

    ragged_rows = [
        {"line": line, "expected_fields": len(names), "actual_fields": len(fields)}
        for line, fields in rows
        if len(fields) != len(names)
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns = []
    high_null_columns = []
    type_drift = []
    for index, name in enumerate(names):
        cells = []
        null_count = 0
        type_counts: dict[str, int] = {}
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else ""
            value_type = _classify(value)
            if value_type is None:
                null_count += 1
                continue
            cells.append((line, value, value_type))
            type_counts[value_type] = type_counts.get(value_type, 0) + 1

        column_type = _infer_column_type(type_counts)
        compatible = []
        for line, value, value_type in cells:
            if _is_compatible(value_type, column_type):
                compatible.append(_convert(value, column_type))
            else:
                type_drift.append(
                    {
                        "line": line,
                        "column": index,
                        "name": name,
                        "expected": column_type,
                        "actual": value_type,
                        "value": value,
                    }
                )

        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(compatible) if compatible else None,
                "max": max(compatible) if compatible else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            high_null_columns.append({"column": index, "name": name, "null_rate": null_rate})

    type_drift.sort(key=lambda item: (item["line"], item["column"]))

    return {
        "dialect": {"delimiter": detected_delimiter, "quotechar": quotechar},
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }
