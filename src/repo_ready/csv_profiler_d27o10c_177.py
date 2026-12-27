"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`io`).

:func:`profile_csv` takes CSV text and returns a JSON-serializable report:

- ``dialect``: the delimiter, quote character and line terminator used;
- ``header``: the list of header names (first row);
- ``row_count``: number of data rows (excluding the header);
- ``columns``: one profile per header column, in header order, with
  ``name``, ``index``, ``type`` (``int``, ``float``, ``bool``, ``iso_date``,
  ``string`` or ``empty``), ``null_count``, ``null_rate``,
  ``distinct_count``, ``min`` and ``max`` (``None`` when not applicable);
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number in the text) and ``detail``.

Anomaly kinds:

- ``ragged_row``: a data row whose field count differs from the header;
- ``duplicate_header``: a header name that appears more than once (reported
  once per extra occurrence, at the header line);
- ``high_null_column``: a column whose null rate is at least
  :data:`HIGH_NULL_RATE`;
- ``type_drift``: a non-empty cell whose value does not fit the type inferred
  for its column (the column type is the most specific type that fits all
  non-empty cells; a column mixing ints and strings is ``string``, so drift is
  reported for cells that fall outside a numeric/date/bool column).

Type inference order (most specific first): ``int``, ``float``, ``bool``
(``true``/``false``, case-insensitive), ``iso_date`` (``YYYY-MM-DD``),
``string``. Ints fit ``float``; a column of only ints is ``int``.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

__all__ = [
    "HIGH_NULL_RATE",
    "profile_csv",
    "sniff_dialect",
]

#: Null rate at or above which a column is flagged as ``high_null_column``.
HIGH_NULL_RATE = 0.5

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = {"true", "false"}

_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")


def _classify(value: str) -> str:
    """Return the most specific type name that fits a non-empty cell."""
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _DATE_RE.match(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _fits(value: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    return _classify(value) == column_type or (
        column_type == "float" and _classify(value) == "int"
    )


def _column_type(values: list[str]) -> str:
    """Infer the type of a column: the most specific type fitting a strict
    majority of its non-empty cells (ties and no majority fall back to string).
    """
    if not values:
        return "empty"
    counts: dict[str, int] = {}
    for v in values:
        kind = _classify(v)
        counts[kind] = counts.get(kind, 0) + 1
    total = len(values)
    # Numeric kinds combine: ints also fit float.
    numeric = counts.get("int", 0) + counts.get("float", 0)
    if counts.get("int", 0) * 2 > total and not counts.get("float", 0):
        return "int"
    if numeric * 2 > total:
        return "float"
    for candidate in ("bool", "iso_date"):
        if counts.get(candidate, 0) * 2 > total:
            return candidate
    return "string"


def _bounds(values: list[str], column_type: str) -> tuple[Any, Any]:
    if not values or column_type in ("string", "empty"):
        if column_type == "string" and values:
            ordered = sorted(values)
            return ordered[0], ordered[-1]
        return None, None
    if column_type == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if column_type == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    if column_type == "iso_date":
        return min(values), max(values)
    if column_type == "bool":
        lowered = sorted({v.lower() for v in values})
        return lowered[0], lowered[-1]
    return None, None


def sniff_dialect(text: str) -> dict[str, str]:
    """Return the detected CSV dialect of ``text``.

    Uses :class:`csv.Sniffer` restricted to the common delimiters; falls back
    to comma-separated, double-quoted, LF-terminated when detection fails.
    The result has ``delimiter``, ``quotechar`` and ``lineterminator`` keys.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    default = {"delimiter": ",", "quotechar": '"', "lineterminator": "\n"}
    sample = text[:8192]
    if not sample.strip():
        return default
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
        quotechar = dialect.quotechar or '"'
    except csv.Error:
        delimiter, quotechar = ",", '"'
    terminator = "\r\n" if "\r\n" in text else "\n"
    return {
        "delimiter": delimiter,
        "quotechar": quotechar,
        "lineterminator": terminator,
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_rate: float = HIGH_NULL_RATE,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides dialect sniffing when given; it must be a single
    character. ``high_null_rate`` must be within ``0.0``..``1.0``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for an invalid delimiter or threshold.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError("delimiter must be a single character")
    if isinstance(high_null_rate, bool) or not isinstance(high_null_rate, (int, float)):
        raise ValueError("high_null_rate must be a number")
    if not 0.0 <= high_null_rate <= 1.0:
        raise ValueError("high_null_rate must be between 0 and 1")

    dialect = sniff_dialect(text)
    if delimiter is not None:
        dialect["delimiter"] = delimiter

    if not text.strip():
        return {
            "dialect": dialect,
            "header": [],
            "row_count": 0,
            "columns": [],
            "anomalies": [],
        }

    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    rows: list[tuple[int, list[str]]] = []
    for row in reader:
        rows.append((reader.line_num, row))

    header_line, header = rows[0]
    header = [h.strip() for h in header]
    data = rows[1:]

    anomalies: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for name in header:
        seen[name] = seen.get(name, 0) + 1
    emitted: set[str] = set()
    for name in header:
        if seen[name] > 1 and name not in emitted:
            emitted.add(name)
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "detail": f"header {name!r} appears {seen[name]} times",
                }
            )

    width = len(header)
    cells: list[list[str]] = [[] for _ in range(width)]
    for line, row in data:
        if not row:
            continue
        if len(row) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "detail": f"expected {width} fields, got {len(row)}",
                }
            )
        for i in range(width):
            cells[i].append(row[i] if i < len(row) else "")

    row_count = sum(1 for _, row in data if row)
    columns: list[dict[str, Any]] = []
    for i, name in enumerate(header):
        raw = cells[i]
        non_empty = [v.strip() for v in raw if v.strip() != ""]
        null_count = len(raw) - len(non_empty)
        null_rate = round(null_count / len(raw), 6) if raw else 0.0
        col_type = _column_type(non_empty)
        fitting = [v for v in non_empty if _fits(v, col_type)]
        low, high = _bounds(fitting, col_type)
        if col_type == "bool":
            normalized = {v.lower() for v in non_empty}
        else:
            normalized = set(non_empty)
        columns.append(
            {
                "name": name,
                "index": i,
                "type": col_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(normalized),
                "min": low,
                "max": high,
            }
        )
        if raw and null_rate >= high_null_rate:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": header_line,
                    "detail": f"column {name!r} null rate {null_rate}",
                }
            )

    for i, name in enumerate(header):
        col_type = columns[i]["type"]
        if col_type in ("string", "empty"):
            continue
        for line, row in data:
            if not row or len(row) != width:
                continue
            value = row[i].strip()
            if value and not _fits(value, col_type):
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "detail": f"column {name!r} expected {col_type}, got {value!r}",
                    }
                )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], a["detail"]))
    return {
        "dialect": dialect,
        "header": header,
        "row_count": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }
