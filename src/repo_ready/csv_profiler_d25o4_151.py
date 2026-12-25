"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`json`).

:func:`profile_csv` takes CSV text and returns a JSON-serializable dict:

- ``dialect``: detected delimiter, quote character and line terminator style;
- ``header``: the header names in column order;
- ``columns``: one entry per header column, in column order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  ``null_count``, ``null_rate``, ``distinct_count``, and ``min``/``max``
  bounds (``None`` when the column has no non-null values);
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number of the offending record) and ``detail``.

Anomaly kinds:

- ``duplicate_header``: a header name repeats; reported on the header line.
- ``ragged_row``: a data row has a different number of fields than the header.
- ``type_drift``: a value does not match the type inferred for its column.
  The column type is the majority per-value type (ints and floats together
  make ``float``); a tie or a string majority makes the column ``string``, and
  string columns never report drift.
- ``high_null_column``: a column's null rate is at or above ``high_null_threshold``.

Empty cells are nulls. Rows are numbered by physical line in the input text,
counting from 1 for the header; multi-line quoted fields are counted by their
starting line.
"""

from __future__ import annotations

import csv
import io
from datetime import date
from typing import Any

__all__ = ["profile_csv", "infer_type", "ANOMALY_KINDS", "TYPES"]

#: Column types from most to least specific (string is the fallback).
TYPES = ("int", "float", "bool", "iso_date", "string")

#: Anomaly kinds reported by :func:`profile_csv`.
ANOMALY_KINDS = ("duplicate_header", "ragged_row", "type_drift", "high_null_column")

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_BOOL_VALUES = frozenset({"true", "false"})


def _is_int(value: str) -> bool:
    try:
        int(value)
    except ValueError:
        return False
    return True


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _is_bool(value: str) -> bool:
    return value.lower() in _BOOL_VALUES


def _is_iso_date(value: str) -> bool:
    # date.fromisoformat accepts only YYYY-MM-DD on the supported Python versions
    # for this check; the length guard keeps the accepted shape strict.
    if len(value) != 10:
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


_CHECKS = {
    "int": _is_int,
    "float": _is_float,
    "bool": _is_bool,
    "iso_date": _is_iso_date,
}


def infer_type(value: str) -> str:
    """Return the most specific type name that fits ``value``.

    Empty values are not typed by this function; callers treat them as nulls.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be a str, got {type(value).__name__}")
    for name in ("int", "float", "bool", "iso_date"):
        if _CHECKS[name](value.strip()):
            return name
    return "string"


def _sniff_dialect(text: str) -> dict[str, str]:
    """Detect delimiter and quote character; fall back to the excel dialect."""
    delimiter, quotechar = ",", '"'
    sample = text[:4096]
    if sample.strip():
        try:
            found = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            delimiter, quotechar = found.delimiter, found.quotechar or '"'
        except csv.Error:
            pass
    if "\r\n" in text:
        terminator = "CRLF"
    elif "\n" in text:
        terminator = "LF"
    elif "\r" in text:
        terminator = "CR"
    else:
        terminator = "none"
    return {"delimiter": delimiter, "quotechar": quotechar, "line_terminator": terminator}


def _column_type(values: list[str]) -> str:
    """Return the column type for its non-null stripped values.

    Ints and floats together form a ``float`` column. Otherwise the most common
    per-value type wins; a tie, or a string majority, gives ``string``.
    """
    if not values:
        return "string"
    kinds = [infer_type(v) for v in values]
    counts = {k: kinds.count(k) for k in set(kinds)}
    if set(counts) <= {"int", "float"} and "float" in counts:
        return "float"
    if len(counts) == 1:
        return kinds[0]
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], TYPES.index(kv[0])))
    (best, best_count), (_, second_count) = ranked[0], ranked[1]
    if best_count > second_count and best != "string":
        return best
    return "string"


def _fits(value: str, column_type: str) -> bool:
    kind = infer_type(value)
    if kind == column_type:
        return True
    return column_type == "float" and kind == "int"


def _numeric_or_text(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    return value


def _bounds(values: list[str], column_type: str) -> tuple[Any, Any]:
    if not values or column_type == "bool":
        return None, None
    converted = [_numeric_or_text(v, column_type) for v in values]
    return min(converted), max(converted)


def profile_csv(
    text: str, *, high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    Ragged rows are reported and excluded from column statistics; they never
    shift later rows. Column statistics use only well-formed rows.

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`ValueError` when ``high_null_threshold`` is not in ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError("high_null_threshold must be a number")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")

    dialect = _sniff_dialect(text)
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    anomalies: list[dict[str, Any]] = []
    header: list[str] = []
    header_line = 0
    rows: list[tuple[int, list[str]]] = []  # (1-based start line, fields)
    # reader.line_num counts lines consumed so far, so the next record starts
    # on line_num + 1. Blank lines come back as [] and are skipped.
    while True:
        start = reader.line_num + 1
        try:
            record = next(reader)
        except StopIteration:
            break
        if not record:
            continue
        if not header:
            header, header_line = record, start
            continue
        rows.append((start, record))

    if not header:
        return {"dialect": dialect, "header": [], "row_count": 0, "columns": [], "anomalies": []}

    seen: set[str] = set()
    for name in header:
        if name in seen:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line,
                 "detail": f"duplicate header name {name!r}"}
            )
        seen.add(name)

    width = len(header)
    good: list[tuple[int, list[str]]] = []
    for start, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": start,
                 "detail": f"expected {width} fields, got {len(fields)}"}
            )
        else:
            good.append((start, fields))

    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in good]
        present = [(line, cell.strip()) for line, cell in cells if cell.strip() != ""]
        nulls = len(cells) - len(present)
        values = [v for _, v in present]
        column_type = _column_type(values)
        for line, value in present:
            if column_type != "string" and not _fits(value, column_type):
                anomalies.append(
                    {"kind": "type_drift", "line": line,
                     "detail": f"column {name!r} expected {column_type}, got {value!r}"}
                )
        null_rate = round(nulls / len(cells), 6) if cells else 0.0
        if cells and null_rate >= high_null_threshold:
            anomalies.append(
                {"kind": "high_null_column", "line": header_line,
                 "detail": f"column {name!r} null rate {null_rate} >= {high_null_threshold}"}
            )
        # Bounds use only values that fit the column type; drifted values are
        # reported as anomalies and must not break the numeric conversion.
        fitting = [v for v in values if column_type == "string" or _fits(v, column_type)]
        low, high = _bounds(fitting, column_type)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": low,
                "max": high,
            }
        )

    return {
        "dialect": dialect,
        "header": list(header),
        "row_count": len(rows),
        "columns": columns,
        "anomalies": anomalies,
    }
