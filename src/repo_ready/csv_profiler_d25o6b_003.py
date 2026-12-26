"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the standard :mod:`csv` module only and
returns a plain :class:`dict` (JSON-serializable, columns in header order)
describing:

- the detected dialect (delimiter and quote character);
- per column: inferred type (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), null count and rate, distinct non-null value count, and
  min/max bounds of the conforming values;
- ragged rows (field count differs from the header);
- duplicate header names;
- high-null columns;
- type-drift cells, each with its exact 1-based physical line number.

Type rules
----------
* Empty (after stripping whitespace) cells and absent trailing fields are
  nulls and take no part in typing.
* The most common type among the non-null cells decides the column type.
  An ``int`` cell counts as ``float`` once the column holds a ``float`` cell.
* Ties are broken by the type of the first non-null cell among the tied
  types, which keeps the result deterministic.
* Every non-null cell whose type differs from the column type is type drift,
  regardless of how many rows the column has.
* An all-null column is reported as ``string``.

Line numbers are physical line numbers in the input text (the header is the
first non-blank record).  Blank lines are skipped and are not data rows.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import math
import re
from typing import Any

__all__ = ["profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = frozenset({"true", "false"})


def _classify(value: str) -> str:
    """Return the type class of a single non-null, stripped cell."""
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


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most consistent multi-field rows."""
    best_delimiter = ","
    best_score = -1
    for delimiter in CANDIDATE_DELIMITERS:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        width: int | None = None
        score = 0
        for record in reader:
            if not record:
                continue
            if width is None:
                width = len(record)
                if width < 2:
                    break
            if len(record) == width:
                score += 1
        if width is not None and width >= 2 and score > best_score:
            best_delimiter = delimiter
            best_score = score
    return best_delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if not fields:
            continue
        records.append((start_line, fields))
    return records


def _profile_column(
    index: int,
    name: str,
    entries: list[tuple[int, str | None]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Profile one column.

    ``entries`` is a list of ``(line, value)`` per data row, where ``value`` is
    the stripped cell text or ``None`` for a null/absent field.
    """
    non_null: list[tuple[int, str, str]] = []  # (line, value, class)
    for line, value in entries:
        if value is None or value == "":
            continue
        non_null.append((line, value, _classify(value)))

    null_count = row_count - len(non_null)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0

    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for position, (_, _, cls) in enumerate(non_null):
        counts[cls] = counts.get(cls, 0) + 1
        first_seen.setdefault(cls, position)
    has_float = counts.get("float", 0) > 0

    def effective(cls: str) -> str:
        return "float" if cls == "int" and has_float else cls

    merged: dict[str, int] = {}
    merged_first: dict[str, int] = {}
    for position, (_, _, cls) in enumerate(non_null):
        eff = effective(cls)
        merged[eff] = merged.get(eff, 0) + 1
        merged_first.setdefault(eff, position)

    if merged:
        top = max(merged.values())
        tied = [cls for cls, count in merged.items() if count == top]
        column_type = min(tied, key=lambda cls: merged_first[cls])
    else:
        column_type = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[str] = []
    for line, value, cls in non_null:
        eff = effective(cls)
        if eff != column_type:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "value": value,
                    "expected_type": column_type,
                    "observed_type": cls,
                }
            )
        else:
            conforming.append(value)

    minimum: Any = None
    maximum: Any = None
    if column_type == "int" and conforming:
        numbers = [int(v) for v in conforming]
        minimum, maximum = min(numbers), max(numbers)
    elif column_type == "float" and conforming:
        numbers_f = [float(v) for v in conforming]
        minimum, maximum = min(numbers_f), max(numbers_f)
    elif column_type in ("iso_date", "string") and conforming:
        minimum, maximum = min(conforming), max(conforming)

    report = {
        "index": index,
        "name": name,
        "type": column_type,
        "row_count": row_count,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": minimum,
        "max": maximum,
        "high_null": bool(row_count) and null_rate >= high_null_threshold,
        "drift_count": len(drift),
    }
    return report, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect detection.  A column is ``high_null`` when
    its null rate is at least ``high_null_threshold``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    if text.startswith("\ufeff"):
        text = text[1:]
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    dialect = {"delimiter": delimiter, "quotechar": '"'}
    records = _read_records(text, delimiter)
    if not records:
        return {
            "dialect": dialect,
            "header_line": None,
            "row_count": 0,
            "columns": [],
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
        }

    header_line, header = records[0]
    names = [field.strip() for field in header]
    data = records[1:]
    row_count = len(data)
    width = len(names)

    ragged_rows: list[dict[str, Any]] = []
    for line, fields in data:
        if len(fields) != width:
            ragged_rows.append(
                {"line": line, "expected": width, "actual": len(fields)}
            )

    seen: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        seen.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "indices": indices}
        for name, indices in seen.items()
        if len(indices) > 1
    ]

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        entries: list[tuple[int, str | None]] = []
        for line, fields in data:
            if index < len(fields):
                entries.append((line, fields[index].strip()))
            else:
                entries.append((line, None))
        report, drift = _profile_column(
            index, name, entries, row_count, high_null_threshold
        )
        columns.append(report)
        type_drift.extend(drift)

    type_drift.sort(key=lambda item: (item["line"], item["index"]))

    return {
        "dialect": dialect,
        "header_line": header_line,
        "row_count": row_count,
        "columns": columns,
        "duplicate_headers": duplicate_headers,
        "ragged_rows": ragged_rows,
        "high_null_columns": [c["name"] for c in columns if c["high_null"]],
        "type_drift": type_drift,
    }
