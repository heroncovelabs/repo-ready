"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module, treats the first non-blank record as the header and returns a
JSON-serializable report.

Dialect: the delimiter is the candidate in :data:`DELIMITER_CANDIDATES` that
occurs most often in the first non-blank line (ties go to the earlier
candidate; ``,`` when nothing matches), unless one is passed explicitly.

Schema, per column (in header order):

* ``type``: one of ``int``, ``float``, ``bool``, ``iso_date``, ``string``.
  Each non-null cell is classified on its own; a column mixing only ``int``
  and ``float`` cells is ``float``, otherwise the most frequent kind wins
  (ties follow :data:`TYPES` order).  An all-null column is ``string``.
* ``null_count`` / ``null_rate``: cells that are empty or one of
  :data:`NULL_TOKENS` (case-insensitive); cells missing from short rows count
  as null.  ``null_rate`` is rounded to 4 decimals.
* ``distinct_count``: distinct non-null (stripped) values.
* ``min`` / ``max``: bounds over the cells matching the column type, as
  numbers for ``int``/``float``, booleans for ``bool`` and strings otherwise;
  ``None`` when there are no such cells.

Anomalies, every line number being the 1-based physical line on which the
record starts:

* ``ragged_rows``: records whose field count differs from the header's.
* ``duplicate_headers``: header names used by more than one column, with the
  1-based column positions.
* ``high_null_columns``: columns whose ``null_rate`` is at least
  ``null_threshold``, with the lines of their null cells.
* ``type_drift``: cells whose kind disagrees with the column type.

Output is deterministic: columns follow header order and anomalies are sorted
by line, then column position.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")

NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

TYPES = ("int", "float", "bool", "iso_date", "string")

_BOOL_TOKENS = {"true": True, "false": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the kind of a single non-null cell (one of :data:`TYPES`)."""
    text = value.strip()
    if text.lower() in _BOOL_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best, best_count = ",", 0
    for candidate in DELIMITER_CANDIDATES:
        count = first_line.count(candidate)
        if count > best_count:
            best, best_count = candidate, count
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every record that is not a blank line."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if len(fields) > 1 or (fields and fields[0].strip()):
            records.append((start_line, fields))
    return records


def _column_type(kinds: Counter[str]) -> str:
    if not kinds:
        return "string"
    if set(kinds) == {"int", "float"}:
        return "float"
    return max(TYPES, key=lambda kind: (kinds[kind], -TYPES.index(kind)))


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> Any:
    text = value.strip()
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_TOKENS[text.lower()]
    return text


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]], null_threshold: float
) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]:
    null_lines = [line for line, value in cells if _is_null(value)]
    present = [(line, value, classify_value(value)) for line, value in cells if not _is_null(value)]
    column_type = _column_type(Counter(kind for _, _, kind in present))

    bounds = [_convert(value, column_type) for _, value, kind in present if _matches(kind, column_type)]
    row_count = len(cells)
    null_rate = round(len(null_lines) / row_count, 4) if row_count else 0.0
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "row_count": row_count,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value.strip() for _, value, _ in present}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }

    high_null = None
    if row_count and null_rate >= null_threshold:
        high_null = {"position": position, "name": name, "null_rate": null_rate, "lines": null_lines}

    drift = [
        {
            "line": line,
            "position": position,
            "name": name,
            "expected": column_type,
            "actual": kind,
            "value": value,
        }
        for line, value, kind in present
        if not _matches(kind, column_type)
    ]
    return profile, high_null, drift


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    delimiter = delimiter or _detect_delimiter(text)
    records = _read_records(text, delimiter)
    anomalies: dict[str, list[dict[str, Any]]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, header = records[0]
    header = [name.strip() for name in header]
    rows = records[1:]
    report.update(header_line=header_line, header=header, row_count=len(rows))

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "positions": found} for name, found in positions.items() if len(found) > 1
    ]

    anomalies["ragged_rows"] = [
        {"line": line, "expected": len(header), "actual": len(fields)}
        for line, fields in rows
        if len(fields) != len(header)
    ]

    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        profile, high_null, column_drift = _profile_column(index + 1, name, cells, null_threshold)
        report["columns"].append(profile)
        if high_null is not None:
            anomalies["high_null_columns"].append(high_null)
        drift.extend(column_drift)
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["position"]))
    return report
