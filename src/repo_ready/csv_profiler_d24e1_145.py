"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a plain, JSON-serializable report:

* ``dialect``: the delimiter (sniffed among ``, ; TAB |`` unless given) and
  quote character used for parsing;
* ``columns``: one profile per header column, in column order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct count and ``min``/``max`` bounds;
* ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each located by its 1-based physical line number.

The first non-blank record is the header; blank lines are ignored.  Cells are
stripped before classification.  Empty cells and the tokens ``null``,
``none``, ``na`` and ``n/a`` (any case) are nulls, and cells missing from short
rows count as nulls too.  Cells beyond the header width are ignored.

A column takes the most specific type that a strict majority of its non-null
cells conform to (ints also conform to ``float``); otherwise it is a
``string`` column.  Non-null cells that do not conform to the column type are
reported as type drift and excluded from the ``min``/``max`` bounds.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence
from datetime import date
from typing import Any

__all__ = ["profile_csv"]

NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_LINES = 20
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Candidate column types, most specific first; "string" accepts everything.
_TYPE_PRECEDENCE = ("int", "bool", "iso_date", "float")


def _classify(value: str) -> str | None:
    """Return the kind of a stripped cell, or ``None`` for a null."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    if column_type == "float":
        return kind in ("int", "float")
    return kind == column_type


def _infer_type(kinds: Sequence[str]) -> str:
    best, best_support = "string", 0
    for candidate in _TYPE_PRECEDENCE:
        support = sum(_conforms(kind, candidate) for kind in kinds)
        if support > best_support:
            best, best_support = candidate, support
    return best if best_support * 2 > len(kinds) else "string"


def _convert(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    sample = "".join(text.splitlines(keepends=True)[:_SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, row)`` pairs for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides sniffing.  A column is reported as high-null when
    its null rate is at least ``null_threshold`` (and it has data rows).
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    (header_line, raw_header), rows = records[0], records[1:]
    header = [name.strip() for name in raw_header]
    width = len(header)
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    # Per column: (line, stripped value, kind) for every non-null cell.
    cells: list[list[tuple[int, str, str]]] = [[] for _ in header]
    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(row)})
        for position, raw in enumerate(row[:width]):
            value = raw.strip()
            kind = _classify(value)
            if kind is not None:
                cells[position].append((line, value, kind))

    drift: list[dict[str, Any]] = []
    for position, name in enumerate(header):
        index = position + 1
        column_cells = cells[position]
        column_type = _infer_type([kind for _, _, kind in column_cells])
        null_count = len(rows) - len(column_cells)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        bounds = []
        for line, value, kind in column_cells:
            if _conforms(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                drift.append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in column_cells}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if rows and null_rate >= null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "index": index, "null_rate": null_rate}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["index"]))
    return report
