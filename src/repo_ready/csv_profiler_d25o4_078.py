"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the standard library :mod:`csv` module,
treats the first non-blank record as the header and profiles every column:

- the inferred type (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``; ``None`` when a column holds no values at all);
- null count and null rate (missing cells of short rows count as nulls);
- the number of distinct non-null values;
- ``min``/``max`` bounds (numeric for ``int``/``float``, booleans for
  ``bool``, lexicographic for ``iso_date`` and ``string``).

It also reports data-quality anomalies:

- ``ragged_rows``: records whose field count differs from the header;
- ``duplicate_headers``: header names used by more than one column;
- ``high_null_columns``: columns whose null rate exceeds a threshold;
- ``type_drift``: cells whose type disagrees with the column's dominant type.

Line numbers are 1-based physical line numbers of the first line of the
record, so records spanning several lines (quoted newlines) are reported
where they start.  The result is a plain :class:`dict` whose columns follow
header order, so it can be serialized directly to JSON.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

_BOM = "\N{BYTE ORDER MARK}"
_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_DEFAULT_NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = {"true": True, "false": False}
# Precedence used to break ties when choosing a column's dominant type.
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the first line into most fields."""
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best, best_fields = _DELIMITER_CANDIDATES[0], 0
    for candidate in _DELIMITER_CANDIDATES:
        fields = len(next(csv.reader([first_line], delimiter=candidate), []))
        if fields > best_fields:
            best, best_fields = candidate, fields
    return best


def _classify(value: str) -> str:
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value) and math.isfinite(float(value)):
        return "float"
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _DATE_RE.match(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _family(kind: str) -> str:
    """Merge ``int`` into ``float`` so mixed numeric columns do not drift."""
    return "float" if kind == "int" else kind


def _column_type(kinds: Counter[str]) -> str | None:
    if not kinds:
        return None
    if set(kinds) <= {"int", "float"}:
        return "float" if "float" in kinds else "int"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "string"


def _dominant_family(kinds: Counter[str]) -> str:
    families: Counter[str] = Counter()
    for kind, count in kinds.items():
        families[_family(kind)] += count
    dominant = min(families, key=lambda fam: (-families[fam], _TYPE_ORDER.index(fam)))
    if dominant == "float" and "float" not in kinds:
        return "int"
    return dominant


def _convert(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOL_VALUES[value.lower()]
    return value


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        records.append((start_line, row))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] | set[str] | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and detect data-quality anomalies.

    ``delimiter`` defaults to the best of ``, ; TAB |`` for the first line.
    ``null_tokens`` are compared case-insensitively after stripping
    whitespace.  A column is flagged as high-null when its null rate is
    strictly greater than ``high_null_threshold``.
    """
    if text.startswith(_BOM):
        text = text[len(_BOM):]
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    if null_tokens is None:
        null_tokens = _DEFAULT_NULL_TOKENS
    nulls = {token.lower() for token in null_tokens}

    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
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

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report.update(
        header=header,
        header_line=header_line,
        row_count=len(rows),
        column_count=len(header),
    )

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "indices": indices, "line": header_line}
            )

    # Per column: list of (line, stripped value) for non-null cells.
    values: list[list[tuple[int, str]]] = [[] for _ in header]
    null_counts = [0] * len(header)
    for line, row in rows:
        if len(row) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(row)}
            )
        for index in range(len(header)):
            cell = row[index].strip() if index < len(row) else ""
            if cell.lower() in nulls:
                null_counts[index] += 1
            else:
                values[index].append((line, cell))

    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = values[index]
        kinds = Counter(_classify(value) for _, value in cells)
        column_type = _column_type(kinds)
        null_rate = round(null_counts[index] / len(rows), 6) if rows else 0.0
        bounds = [_convert(value, column_type) for _, value in cells] if column_type else []
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_counts[index],
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in cells}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
                "type_counts": {kind: kinds[kind] for kind in _TYPE_ORDER if kinds[kind]},
            }
        )
        if rows and null_rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": index, "name": name, "null_rate": null_rate}
            )
        if len(kinds) > 1:
            expected = _dominant_family(kinds)
            for line, value in cells:
                actual = _classify(value)
                if _family(actual) != _family(expected):
                    drift.append(
                        {
                            "line": line,
                            "index": index,
                            "column": name,
                            "value": value,
                            "expected": expected,
                            "actual": actual,
                        }
                    )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["index"]))
    return report
