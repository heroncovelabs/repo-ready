"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.

Dialect
-------
Unless a ``delimiter`` is given, it is sniffed from ``,``, ``;``, tab and
``|`` with :class:`csv.Sniffer`, falling back to ``,``.

Values
------
Each cell is stripped of surrounding whitespace.  Empty cells and the
case-insensitive markers ``null``, ``none``, ``na``, ``n/a`` and ``nan`` are
nulls.  Other cells are classified, in this order, as:

``int``       optional sign followed by digits (``1``, ``-42``)
``float``     a finite decimal or exponent number (``1.5``, ``2e3``)
``bool``      ``true`` or ``false`` (case-insensitive)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Columns
-------
A column's type is the most common value type among its non-null cells,
where ``int`` cells count towards ``float`` when the column also holds
floats.  Ties are broken by the order above; an all-null column is
``string``.  ``null_rate`` is nulls divided by data rows (rounded to six
places; ``0.0`` without rows), ``distinct_count`` counts distinct non-null
values, and ``min``/``max`` are taken over the cells that conform to the
column type (numbers for ``int``/``float``, booleans for ``bool``, ISO
strings for ``iso_date`` and lexicographic order for ``string``).

Anomalies
---------
``ragged_row``      a data row whose field count differs from the header;
                    missing trailing cells count as nulls, extra cells are
                    ignored.
``duplicate_header`` a header name used by more than one column.
``high_null``       a column whose null rate exceeds ``null_threshold``.
``type_drift``      a non-null cell that does not conform to its column type.

Every anomaly carries ``kind``, ``line`` (the 1-based physical line where
the record starts, or ``None`` for column-level findings) and ``column``
(0-based column index, or ``None``).  Anomalies are sorted by line, column
and kind, with column-level findings last.  Columns are reported in header
order, so the report is deterministic and JSON-serializable.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any, Iterator

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_MARKERS = frozenset({"", "null", "none", "na", "n/a", "nan"})
SNIFF_DELIMITERS = ",;\t|"
DEFAULT_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_MARKERS


def classify_value(value: str) -> str:
    """Return the type name of a single non-null cell."""
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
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


def _conforms(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type, column_type) == ("int", "float")


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:65536], delimiters=SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _records(text: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(start_line, fields)`` for each non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    next_line = 1
    for fields in reader:
        start_line = next_line
        next_line = reader.line_num + 1
        if fields and any(field.strip() for field in fields):
            yield start_line, fields


def _infer_type(value_types: list[str]) -> str:
    counts = Counter(value_types)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    return max(TYPE_ORDER, key=lambda name: (counts[name], -TYPE_ORDER.index(name)))


def _sort_key(anomaly: dict[str, Any]) -> tuple:
    line, column = anomaly["line"], anomaly["column"]
    return (
        line is None,
        line or 0,
        column is None,
        column or 0,
        anomaly["kind"],
    )


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_records(text, delimiter))
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    header = [name.strip() for name in header]
    rows = records[1:]
    width = len(header)
    anomalies: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": indices[1],
                    "name": name,
                    "indices": indices,
                }
            )

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "expected": width,
                    "actual": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index].strip() if index < len(fields) else "") for line, fields in rows]
        present = [(line, cell, classify_value(cell)) for line, cell in cells if not is_null(cell)]
        null_lines = [line for line, cell in cells if is_null(cell)]
        column_type = _infer_type([value_type for _, _, value_type in present])

        conforming = []
        for line, cell, value_type in present:
            if _conforms(value_type, column_type):
                conforming.append(_convert(cell, column_type))
            else:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": index,
                        "name": name,
                        "expected": column_type,
                        "actual": value_type,
                        "value": cell,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        if null_rate > null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": None,
                    "column": index,
                    "name": name,
                    "null_rate": null_rate,
                    "lines": null_lines,
                }
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({cell for _, cell, _ in present}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )

    anomalies.sort(key=_sort_key)
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=width,
        columns=columns,
        anomalies=anomalies,
    )
    return report
