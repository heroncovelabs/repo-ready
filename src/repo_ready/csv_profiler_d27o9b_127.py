"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`json`).  The entry
point :func:`profile_csv` takes CSV *text* and returns a JSON-serializable
dict with:

- ``dialect``: the delimiter, quote character and line terminator detected
  from the text (``csv.Sniffer`` restricted to a fixed candidate set, with a
  comma fallback so the result never depends on sniffer heuristics beyond it);
- ``columns``: one entry per header column, in header order, each with
  ``name``, ``index``, ``type`` (one of ``int``, ``float``, ``bool``,
  ``iso_date``, ``string``, ``empty``), ``null_count``, ``null_rate``,
  ``distinct_count``, and ``min``/``max`` bounds (``None`` when not
  meaningful for the type);
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number of the offending row in the source text) and ``detail``.

Anomaly kinds:

- ``ragged_row``: a data row whose field count differs from the header;
- ``duplicate_header``: a header name that appears more than once (reported
  once per extra occurrence, at line 1);
- ``high_null_column``: a column whose null rate is at least
  ``high_null_threshold``;
- ``type_drift``: a data row whose value in a column does not match the
  type inferred for that column by the majority of its non-null values.

Null values are empty strings or whitespace-only cells.  Everything is
deterministic: no randomness, no clock, and output is sorted by column
order and by ``(line, kind, detail)``.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "TYPES", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

#: Column types, in the order they are tried during inference.
TYPES = ("int", "float", "bool", "iso_date", "string")

_BOOL_VALUES = frozenset({"true", "false", "yes", "no"})
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CANDIDATE_DELIMITERS = ",;\t|"


def _is_int(value: str) -> bool:
    try:
        int(value, 10)
    except ValueError:
        return False
    return bool(re.fullmatch(r"[+-]?\d+", value))


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _is_bool(value: str) -> bool:
    return value.lower() in _BOOL_VALUES


def _is_iso_date(value: str) -> bool:
    if not _ISO_DATE_RE.match(value):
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


def _classify(value: str) -> str:
    """Return the narrowest type of one non-null value."""
    for name in ("int", "float", "bool", "iso_date"):
        if _CHECKS[name](value):
            return name
    return "string"


def _is_null(value: str) -> bool:
    return value.strip() == ""


def _detect_dialect(text: str) -> dict[str, Any]:
    """Pick a delimiter from a fixed candidate set, defaulting to comma.

    The line terminator is reported as ``\\r\\n``, ``\\n`` or ``\\r`` based
    on the first terminator found in the text.
    """
    first_line = text.splitlines()[0] if text.splitlines() else ""
    delimiter = ","
    best = -1
    for candidate in _CANDIDATE_DELIMITERS:
        count = first_line.count(candidate)
        if count > best:
            best = count
            delimiter = candidate
    if best <= 0:
        delimiter = ","
    if "\r\n" in text:
        terminator = "\\r\\n"
    elif "\n" in text:
        terminator = "\\n"
    elif "\r" in text:
        terminator = "\\r"
    else:
        terminator = "\\n"
    return {"delimiter": delimiter, "quotechar": '"', "lineterminator": terminator}


def _column_type(classes: Counter) -> str:
    """Return the column type from the class counts of its non-null values.

    A column whose values are all one class gets that class.  A mix of int
    and float values is ``float``.  Otherwise the majority class wins when it
    holds more than half of the values; anything else is ``string``.
    """
    total = sum(classes.values())
    if total == 0:
        return "empty"
    if len(classes) == 1:
        return next(iter(classes))
    if set(classes) <= {"int", "float"}:
        return "float"
    top, count = classes.most_common(1)[0]
    if count * 2 > total:
        return top
    return "string"


def _compatible(value_class: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    if column_type == "float":
        return value_class in ("int", "float")
    return value_class == column_type


def _bounds(values: list[str], column_type: str) -> tuple[Any, Any]:
    """Return (min, max) of the values under the column type, or Nones."""
    if not values or column_type in ("bool", "empty"):
        return None, None
    if column_type in ("int", "float"):
        numbers = [float(v) if column_type == "float" else int(v) for v in values]
        low, high = min(numbers), max(numbers)
        if column_type == "float":
            return low, high
        return low, high
    return min(values), max(values)


def _profile_columns(
    header: list[str],
    rows: list[tuple[int, list[str]]],
    high_null_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Profile well-formed rows ``(line, fields)``; return (columns, anomalies)."""
    columns: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    total_rows = len(rows)
    for index, name in enumerate(header):
        values = [(line, fields[index].strip()) for line, fields in rows]
        non_null = [(line, cell) for line, cell in values if cell != ""]
        null_count = total_rows - len(non_null)
        null_rate = round(null_count / total_rows, 6) if total_rows else 0.0
        classes = Counter(_classify(cell) for _, cell in non_null)
        column_type = _column_type(classes)
        typed = [cell for _, cell in non_null if _compatible(_classify(cell), column_type)]
        low, high = _bounds(typed, column_type)
        columns.append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({cell for _, cell in non_null}),
                "min": low,
                "max": high,
            }
        )
        if total_rows and null_rate >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": 1,
                    "detail": f"column {name!r} null rate {null_rate}",
                }
            )
        if column_type not in ("string", "empty"):
            for line, cell in non_null:
                value_class = _classify(cell)
                if not _compatible(value_class, column_type):
                    anomalies.append(
                        {
                            "kind": "type_drift",
                            "line": line,
                            "detail": f"column {name!r} expected {column_type}, got {value_class}: {cell!r}",
                        }
                    )
    return columns, anomalies


def _parse(text: str) -> tuple[list[str], list[tuple[int, list[str]]], list[dict[str, Any]]]:
    """Split CSV text into header, ``(line, fields)`` data rows and ragged anomalies.

    The line number is the 1-based physical line on which the record starts.
    Blank lines are skipped.  A row whose field count differs from the header
    is reported as ``ragged_row`` and excluded from profiling.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter_of(text))
    header: list[str] = []
    rows: list[tuple[int, list[str]]] = []
    ragged: list[dict[str, Any]] = []
    consumed = 0
    for fields in reader:
        # reader.line_num is the last physical line of the record; the record
        # starts on the line after the previous record ended.
        line = consumed + 1
        consumed = reader.line_num
        if not fields:  # csv yields [] only for truly blank lines
            continue
        if not header:
            header = [f.strip() for f in fields]
            continue
        if len(fields) != len(header):
            ragged.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "detail": f"expected {len(header)} fields, got {len(fields)}",
                }
            )
            continue
        rows.append((line, fields))
    return header, rows, ragged


def delimiter_of(text: str) -> str:
    return _detect_dialect(text)["delimiter"]


def _duplicate_headers(header: list[str]) -> list[dict[str, Any]]:
    """Report each extra occurrence of a header name, at line 1."""
    seen: Counter = Counter()
    found: list[dict[str, Any]] = []
    for name in header:
        seen[name] += 1
        if seen[name] > 1:
            found.append(
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "detail": f"header {name!r} occurs {seen[name]} times",
                }
            )
    return found


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  Empty text (or text with only
    blank lines) yields no columns and no anomalies.

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`ValueError` when ``high_null_threshold`` is not a number in
    ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise ValueError("high_null_threshold must be a number between 0 and 1")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")

    dialect = _detect_dialect(text)
    header, rows, ragged = _parse(text)
    columns, column_anomalies = _profile_columns(header, rows, float(high_null_threshold))
    anomalies = _duplicate_headers(header) + ragged + column_anomalies
    anomalies.sort(key=lambda a: (a["line"], a["kind"], a["detail"]))
    return {
        "dialect": dialect,
        "row_count": len(rows) + len(ragged),
        "data_row_count": len(rows),
        "columns": columns,
        "anomalies": anomalies,
    }
