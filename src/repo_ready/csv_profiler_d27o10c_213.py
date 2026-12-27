"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

:func:`profile_csv` takes CSV *text* and returns a JSON-serializable report:

* ``dialect``: the delimiter used (sniffed from the header record among
  ``, ; TAB |`` unless given explicitly) and the quote character.
* ``columns``: one entry per header column, in header order, with the inferred
  ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), the null
  count and rate, the distinct non-null count and ``min``/``max`` bounds.
* ``anomalies``: ``ragged_rows``, ``duplicate_headers``, ``high_null_columns``
  and ``type_drift``.  Every row-level finding carries the exact 1-based
  physical line number where its record starts.

Type inference: each non-null cell is classified on its own.  The most common
class in a column decides its type; ``int`` cells count as ``float`` once the
column holds any ``float`` cell.  Ties are broken by the fixed order
``int, float, bool, iso_date, string``.  Every other non-null cell is type
drift and is reported with its line, regardless of how short the column is.

Blank lines are ignored.  Only the Python standard library is used and the
output depends only on the input text and the arguments.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["DEFAULT_NULL_THRESHOLD", "TYPE_ORDER", "profile_csv"]

#: A column whose null rate is strictly greater than this is "high-null".
DEFAULT_NULL_THRESHOLD = 0.5

#: Tie-break order for the dominant type of a column.
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

#: Candidate delimiters considered when sniffing the dialect.
_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the type class of a stripped, non-empty cell value."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _to_typed(value: str, kind: str) -> Any:
    """Convert a conforming cell to its comparable Python value."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value  # iso_date (ISO strings order chronologically) and string


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the first record into most fields."""
    best, best_count = ",", 1
    for candidate in _CANDIDATE_DELIMITERS:
        try:
            first = next(csv.reader(io.StringIO(text), delimiter=candidate), [])
        except csv.Error:
            continue
        if len(first) > best_count:
            best, best_count = candidate, len(first)
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, record)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    for record in reader:
        start = previous_line + 1
        previous_line = reader.line_num
        if record:
            records.append((start, record))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  ``null_threshold`` is the null
    rate above which a column is reported as high-null.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)

    if not records:
        header: list[str] = []
        data: list[tuple[int, list[str]]] = []
    else:
        header = records[0][1]
        data = records[1:]

    ragged_rows: list[dict[str, Any]] = []
    for line, record in data:
        if len(record) != len(header):
            ragged_rows.append(
                {"line": line, "expected": len(header), "actual": len(record)}
            )

    # Duplicate headers: names appearing more than once, 1-based positions.
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "positions": pos}
        for name, pos in positions.items()
        if len(pos) > 1
    ]

    row_count = len(data)
    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null: list[str] = []

    for index, name in enumerate(header):
        cells: list[tuple[int, str | None]] = []
        for line, record in data:
            if index < len(record) and record[index].strip() != "":
                cells.append((line, record[index].strip()))
            else:
                cells.append((line, None))

        counts: Counter[str] = Counter(
            _classify(v) for _, v in cells if v is not None
        )
        if counts["float"]:
            counts["float"] += counts.pop("int", 0)  # int folds into float
        present = [k for k in TYPE_ORDER if counts[k]]
        if present:
            dominant = max(present, key=lambda k: (counts[k], -TYPE_ORDER.index(k)))
        else:
            dominant = "string"

        def conforms(kind: str) -> bool:
            return kind == dominant or (dominant == "float" and kind == "int")

        conforming: list[Any] = []
        distinct: set[str] = set()
        for line, value in cells:
            if value is None:
                continue
            distinct.add(value)
            kind = _classify(value)
            if conforms(kind):
                conforming.append(
                    float(value) if dominant == "float" else _to_typed(value, kind)
                )
            else:
                type_drift.append(
                    {
                        "column": name,
                        "line": line,
                        "value": value,
                        "expected_type": dominant,
                        "actual_type": kind,
                    }
                )

        null_count = sum(1 for _, v in cells if v is None)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        if null_rate > null_threshold:
            high_null.append(name)

        if dominant == "bool" or not conforming:
            lo = hi = None
        else:
            lo, hi = min(conforming), max(conforming)

        columns.append(
            {
                "name": name,
                "index": index + 1,
                "type": dominant,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(distinct),
                "min": lo,
                "max": hi,
            }
        )

    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": row_count,
        "column_count": len(header),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null,
            "type_drift": type_drift,
        },
    }
