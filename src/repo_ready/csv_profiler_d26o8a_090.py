"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` sniffs the dialect with :class:`csv.Sniffer` (falling back
to a comma), treats the first non-blank record as the header and infers, for
every column, one of the types ``int``, ``float``, ``bool``, ``iso_date`` or
``string`` together with null statistics, distinct counts and min/max bounds.

Detected anomalies carry exact 1-based physical line numbers (the line on
which the record starts, so quoted multi-line fields are handled):

* ``ragged_row``: a data row whose cell count differs from the header.  Missing
  cells count as nulls; surplus cells are ignored.
* ``duplicate_header``: a header name used by more than one column.
* ``high_null``: a column whose null rate exceeds the configured threshold.
* ``type_drift``: a cell whose type differs from its column's dominant type.

The report contains only JSON-serializable values, lists columns in header
order and sorts anomalies by line, column index and kind, so equal input
always yields an identical report.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

INT = "int"
FLOAT = "float"
BOOL = "bool"
ISO_DATE = "iso_date"
STRING = "string"

DEFAULT_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_SNIFF_SAMPLE_SIZE = 65536
_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "false": False}
_NUMERIC = frozenset({INT, FLOAT})
_ANOMALY_ORDER = ("duplicate_header", "high_null", "ragged_row", "type_drift")


def is_null(value: str) -> bool:
    """Return whether a raw cell counts as missing."""
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the type name of a single non-null cell."""
    text = value.strip()
    if text.lower() in _BOOL_VALUES:
        return BOOL
    if _INT_RE.fullmatch(text):
        return INT
    if _FLOAT_RE.fullmatch(text):
        return FLOAT
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  A column is flagged as
    ``high_null`` when its null rate is strictly greater than
    ``null_threshold``.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")

    dialect = _sniff_dialect(text, delimiter)
    records = _read_records(text, dialect)
    report: dict[str, Any] = {
        "dialect": {"delimiter": dialect.delimiter, "quotechar": dialect.quotechar},
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]
    anomalies = _duplicate_headers(names, header_line)

    for line, cells in rows:
        if len(cells) != len(names):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column_index": None,
                    "expected_cells": len(names),
                    "actual_cells": len(cells),
                }
            )

    columns = []
    for index, name in enumerate(names):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        column, column_anomalies = _profile_column(
            index, name, cells, header_line, null_threshold
        )
        columns.append(column)
        anomalies.extend(column_anomalies)

    anomalies.sort(
        key=lambda item: (
            item["line"],
            -1 if item["column_index"] is None else item["column_index"],
            _ANOMALY_ORDER.index(item["kind"]),
        )
    )
    report.update(
        row_count=len(rows),
        column_count=len(names),
        columns=columns,
        anomalies=anomalies,
    )
    return report


def _sniff_dialect(text: str, delimiter: str | None) -> type[csv.Dialect]:
    if delimiter is not None:
        return type("ExplicitDialect", (csv.excel,), {"delimiter": delimiter})
    try:
        return csv.Sniffer().sniff(
            text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS
        )
    except csv.Error:
        return csv.excel


def _read_records(
    text: str, dialect: type[csv.Dialect]
) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with the line on which each starts."""
    reader = csv.reader(io.StringIO(text), dialect)
    records = []
    start = 1
    for cells in reader:
        if cells:
            records.append((start, cells))
        start = reader.line_num + 1
    return records


def _duplicate_headers(names: list[str], header_line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    return [
        {
            "kind": "duplicate_header",
            "line": header_line,
            "column_index": indexes[0],
            "name": name,
            "column_indexes": indexes,
        }
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    header_line: int,
    null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    null_lines = [line for line, value in cells if is_null(value)]
    values = [(line, value.strip()) for line, value in cells if not is_null(value)]
    kinds = [(line, value, classify_value(value)) for line, value in values]
    counts = Counter(kind for _, _, kind in kinds)

    column_type = _unify(set(counts))
    null_rate = round(len(null_lines) / len(cells), 6) if cells else 0.0
    bounds = [_sort_key(column_type, value) for _, value in values]
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in values}),
        "min": _to_json(column_type, min(bounds)) if bounds else None,
        "max": _to_json(column_type, max(bounds)) if bounds else None,
    }

    anomalies: list[dict[str, Any]] = []
    if null_rate > null_threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": header_line,
                "column_index": index,
                "name": name,
                "null_rate": null_rate,
                "null_lines": null_lines,
            }
        )
    if column_type == STRING and len(counts) > 1:
        # Counter.most_common keeps first-seen order on ties.
        dominant = _unify({counts.most_common(1)[0][0]})
        for line, value, kind in kinds:
            if _unify({kind, dominant}) != dominant:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column_index": index,
                        "name": name,
                        "expected_type": dominant,
                        "actual_type": kind,
                        "value": value,
                    }
                )
    return column, anomalies


def _unify(kinds: set[str]) -> str:
    """Return the narrowest type that holds every kind (ints widen to float)."""
    if not kinds:
        return STRING
    if kinds <= _NUMERIC:
        return FLOAT if FLOAT in kinds else INT
    if len(kinds) == 1:
        return next(iter(kinds))
    return STRING


def _sort_key(column_type: str, value: str) -> Any:
    if column_type == INT:
        return int(value)
    if column_type == FLOAT:
        return float(value)
    if column_type == BOOL:
        return _BOOL_VALUES[value.lower()]
    if column_type == ISO_DATE:
        return date.fromisoformat(value)
    return value


def _to_json(column_type: str, value: Any) -> Any:
    return value.isoformat() if column_type == ISO_DATE else value
