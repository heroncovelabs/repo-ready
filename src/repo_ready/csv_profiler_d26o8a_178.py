"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module only.
The delimiter is sniffed among ``,``, ``;``, tab and ``|`` (falling back to
``,``) unless one is given.  Blank lines are skipped; the first non-blank
record is the header and every following record is a data row.

Value kinds
-----------
Each cell is stripped of surrounding whitespace.  Empty cells and the
case-insensitive tokens ``null``, ``none``, ``na``, ``n/a`` and ``nan`` are
nulls; missing trailing cells of short rows are nulls too.  Other cells are
classified, in this order, as ``bool`` (``true``/``false``), ``int``,
``float`` (finite decimal or exponent notation), ``iso_date`` (a valid
``YYYY-MM-DD`` calendar date) or ``string``.

Column type
-----------
A column whose non-null cells mix ``int`` and ``float`` treats the ints as
floats.  The column type is the most frequent kind; a tie between the most
frequent kinds, or a column with no non-null cells, yields ``string``.  For a
non-``string`` column every non-null cell of another kind is a type-drift
anomaly; ``string`` columns accept every cell.  ``min``/``max`` are taken
over the conforming cells (numbers for ``int``/``float``, booleans for
``bool``, ISO strings for ``iso_date`` and lexicographic strings otherwise),
or ``None`` when there are none.

Anomalies
---------
``duplicate_header``
    A header name (compared after stripping) appears more than once.
``ragged_row``
    A data row has a different number of fields than the header.
``type_drift``
    A cell does not match its column type.
``high_null``
    A column's null rate is at least ``high_null_threshold``.

``line`` is the 1-based physical line on which the record starts (``None``
for ``high_null``); ``column`` is the 1-based column position.  Anomalies are
listed header first, then row anomalies in line and column order, then
``high_null`` in column order.  Columns are reported in header order, so the
whole report is deterministic and JSON-serializable.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

CANDIDATE_DELIMITERS = ",;\t|"
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})
SNIFF_SAMPLE_CHARS = 65536

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a stripped cell, or ``None`` if it is null."""
    if value.lower() in NULL_TOKENS:
        return None
    if value.lower() in ("true", "false"):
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


def _conforms(kind: str, column_type: str) -> bool:
    return column_type == "string" or kind == column_type or (
        kind == "int" and column_type == "float"
    )


def _bound_value(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(
            text[:SNIFF_SAMPLE_CHARS], delimiters=CANDIDATE_DELIMITERS
        )
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record.

    A record is blank when it is empty or a single whitespace-only field.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if fields and not (len(fields) == 1 and not fields[0].strip()):
            records.append((start_line, fields))
    return records


def _column_type(kinds: list[str]) -> str:
    counts = Counter(kinds)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    ranked = counts.most_common()
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return "string"
    return ranked[0][0]


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    width = len(header)
    header_anomalies: list[dict[str, Any]] = []
    row_anomalies: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    for name, cols in positions.items():
        if len(cols) > 1:
            header_anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": cols[1],
                    "message": f"header {name!r} repeated at columns {cols}",
                }
            )

    cells: list[list[tuple[int, str, str]]] = [[] for _ in header]
    null_counts = [0] * width
    for line, fields in rows:
        if len(fields) != width:
            row_anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "message": f"expected {width} fields, found {len(fields)}",
                }
            )
        for index in range(width):
            value = fields[index].strip() if index < len(fields) else ""
            kind = classify_value(value)
            if kind is None:
                null_counts[index] += 1
            else:
                cells[index].append((line, value, kind))

    row_count = len(rows)
    columns = []
    for index, name in enumerate(header):
        position = index + 1
        column_type = _column_type([kind for _, _, kind in cells[index]])
        bounds = []
        for line, value, kind in cells[index]:
            if _conforms(kind, column_type):
                bounds.append(_bound_value(value, column_type))
            else:
                row_anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": position,
                        "message": (
                            f"column {name!r} expected {column_type}, "
                            f"found {kind} {value!r}"
                        ),
                    }
                )
        null_rate = round(null_counts[index] / row_count, 6) if row_count else 0.0
        if row_count and null_rate >= high_null_threshold:
            high_null.append(
                {
                    "kind": "high_null",
                    "line": None,
                    "column": position,
                    "message": f"column {name!r} null rate {null_rate}",
                }
            )
        columns.append(
            {
                "position": position,
                "name": name,
                "type": column_type,
                "null_count": null_counts[index],
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells[index]}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    row_anomalies.sort(key=lambda a: (a["line"], a["column"] or 0))
    report["header"] = header
    report["row_count"] = row_count
    report["columns"] = columns
    report["anomalies"] = header_anomalies + row_anomalies + high_null
    return report
