"""Profile the dialect and schema of CSV text and flag data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a plain ``dict`` report that is JSON serialisable and deterministic:
the same input always yields the same report.

The first non-blank record is the header.  Each column gets:

* ``type``: one of ``int``, ``float``, ``bool``, ``iso_date`` or ``string``,
  chosen from the types of its non-null values.  A mix of ``int`` and
  ``float`` widens to ``float``; any other mix resolves to the most common
  type (ties broken in that order).
* ``null_rate``, ``null_count``, ``distinct_count`` (of non-null values) and
  ``min``/``max`` over the values conforming to the column type.

Anomalies carry exact 1-based physical line numbers of the record start
(quoted fields may span lines) and are reported for:

* ``duplicate_header``: a header name used by more than one column;
* ``ragged_row``: a record whose cell count differs from the header's;
  missing cells count as null and extra cells are ignored;
* ``high_null``: a column whose null rate exceeds ``null_threshold``;
* ``type_drift``: a non-null value not conforming to its column type.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["TYPES", "NULL_TOKENS", "infer_value_type", "profile_csv"]

TYPES = ("bool", "int", "float", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_CANDIDATE_DELIMITERS = ",;\t|"
_BOOL_VALUES = {"true": True, "false": False, "yes": True, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ANOMALY_ORDER = {
    kind: rank
    for rank, kind in enumerate(("duplicate_header", "ragged_row", "type_drift", "high_null"))
}


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def infer_value_type(value: str) -> str:
    """Return the type name of a single non-null cell value."""
    text = value.strip()
    if text.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, column_type: str) -> Any:
    text = value.strip()
    if column_type == "bool":
        return _BOOL_VALUES[text.lower()]
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    return text


def _resolve_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return "string"
    if set(type_counts) == {"int", "float"}:
        return "float"
    return min(type_counts, key=lambda name: (-type_counts[name], TYPES.index(name)))


def _conforms(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` pairs for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    end_line = 0
    for cells in reader:
        start_line = end_line + 1
        end_line = reader.line_num
        if cells:
            records.append((start_line, cells))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serialisable report.

    ``delimiter`` defaults to one sniffed from ``,;\\t|`` (falling back to
    ``,``).  Columns with a null rate strictly above ``null_threshold`` are
    reported as ``high_null``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text) if text.strip() else ","
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    width = len(header)
    anomalies: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "name": name, "columns": indexes}
            )

    cells_by_column: list[list[tuple[int, str]]] = [[] for _ in header]
    for line, cells in rows:
        if len(cells) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(cells)}
            )
        for index in range(width):
            cells_by_column[index].append((line, cells[index] if index < len(cells) else ""))

    columns = []
    for index, (name, cells) in enumerate(zip(header, cells_by_column)):
        typed = [(line, value, infer_value_type(value)) for line, value in cells if not _is_null(value)]
        column_type = _resolve_type(Counter(value_type for _, _, value_type in typed))
        conforming = []
        for line, value, value_type in typed:
            if _conforms(value_type, column_type):
                conforming.append(_convert(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "actual": value_type,
                        "value": value,
                    }
                )
        null_count = len(cells) - len(typed)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0
        if null_rate > null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": None,
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                    "lines": [line for line, value in cells if _is_null(value)],
                }
            )
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value.strip() for _, value, _ in typed}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )

    anomalies.sort(
        key=lambda item: (
            item["line"] if item["line"] is not None else float("inf"),
            _ANOMALY_ORDER[item["kind"]],
            item.get("index", -1),
        )
    )
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
