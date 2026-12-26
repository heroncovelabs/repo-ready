"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`json`).

:func:`profile_csv` takes CSV text and returns a JSON-serializable dict with:

- ``dialect``: the detected delimiter and quote character;
- ``columns``: one entry per header column, in header order, each with
  ``name``, ``index``, ``type`` (``int``, ``float``, ``bool``, ``iso_date``,
  ``string`` or ``empty``), ``null_count``, ``null_rate``, ``distinct_count``,
  ``min`` and ``max`` (ISO-ordered bounds for the inferred type, else ``None``);
- ``rows``: number of data rows read (header excluded);
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical line
  number in the input text) and ``detail``.

Anomaly kinds:

- ``ragged_row``: a data row whose field count differs from the header;
- ``duplicate_header``: a header name that already appeared earlier;
- ``high_null_column``: a column whose null rate is at least the threshold;
- ``type_drift``: a value whose type does not match its column's inferred type.

Type inference uses the non-null values of a column. Each cell is classed as
``int``, ``float``, ``bool``, ``iso_date`` (a real ``YYYY-MM-DD`` calendar date)
or ``string``. The column type is the most common cell kind (ties go to the
narrower kind listed first), except that integers mixed with floats give
``float``. A column with no non-null values is ``empty``. Cells that do not
conform to a typed column are reported as ``type_drift``; a ``string`` column
never drifts.
"""

from __future__ import annotations

import csv
import io
import json
import math
from datetime import date
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv", "to_json"]

#: Null rate at or above which a column is flagged ``high_null_column``.
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_NULL_TOKENS = frozenset({"", "null", "na", "n/a", "none"})
_BOOL_TOKENS = frozenset({"true", "false"})
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
# Kinds are tried narrowest first; "string" is the catch-all.


def _is_null(value: str) -> bool:
    return value.strip().lower() in _NULL_TOKENS


def _is_int(value: str) -> bool:
    text = value.strip()
    if text[:1] in "+-":
        text = text[1:]
    return text.isdigit() and text.isascii()


def _is_float(value: str) -> bool:
    # Non-finite spellings such as "nan" or "inf" stay strings.
    try:
        number = float(value.strip())
    except ValueError:
        return False
    return math.isfinite(number)


def _is_bool(value: str) -> bool:
    return value.strip().lower() in _BOOL_TOKENS


def _is_iso_date(value: str) -> bool:
    text = value.strip()
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        return False
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _detect_dialect(text: str) -> tuple[str, str]:
    """Return (delimiter, quotechar) by sniffing the header line."""
    first = text.splitlines()[0] if text.strip() else ""
    best = ","
    for candidate in (",", ";", "\t", "|"):
        if first.count(candidate) > first.count(best):
            best = candidate
    return best, '"'


def _validate(text: object, high_null_threshold: object) -> None:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= float(high_null_threshold) <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")



def _cell_kind(value: str) -> str:
    """Return the narrowest type of one non-null cell."""
    if _is_int(value):
        return "int"
    if _is_float(value):
        return "float"
    if _is_bool(value):
        return "bool"
    if _is_iso_date(value):
        return "iso_date"
    return "string"


def _column_type(kinds: list[str]) -> str:
    """Return the column type for the cell kinds of its non-null values.

    Integers mixed with floats make a ``float`` column. Otherwise the most
    common cell kind wins; ties go to the earlier kind in order. Cells whose
    kind does not conform to the column type are reported as drift, so a
    mostly-integer column with one stray word is ``int`` plus a drift anomaly.
    """
    if not kinds:
        return "empty"
    if "float" in kinds and set(kinds) <= {"int", "float"}:
        return "float"
    counts = {kind: kinds.count(kind) for kind in _TYPE_ORDER}
    return max(_TYPE_ORDER, key=lambda k: (counts[k], -_TYPE_ORDER.index(k)))


def _conforms(column_type: str, kind: str) -> bool:
    if column_type == "string":
        return True
    if column_type == "float":
        return kind in ("int", "float")
    return kind == column_type


def _bounds(column_type: str, values: list[str]) -> tuple[Any, Any]:
    """Return (min, max) over the non-null values that conform to the type."""
    present = [
        v.strip()
        for v in values
        if not _is_null(v) and _conforms(column_type, _cell_kind(v))
    ]
    if not present or column_type == "empty":
        return None, None
    if column_type == "int":
        nums = [int(v) for v in present]
        return min(nums), max(nums)
    if column_type == "float":
        floats = [float(v) for v in present]
        return min(floats), max(floats)
    if column_type == "bool":
        flags = [v.lower() == "true" for v in present]
        return min(flags), max(flags)
    # iso_date and string: ISO dates order chronologically as text.
    return min(present), max(present)


def profile_csv(text: str, *, high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    Blank lines are skipped. Ragged rows are profiled by position: a missing
    cell counts as null and an extra cell is ignored. Line numbers are the
    1-based physical lines where each row starts.

    Raises :class:`TypeError` for a non-string ``text`` or a non-numeric
    threshold, and :class:`ValueError` for a threshold outside ``[0, 1]``.
    """
    _validate(text, high_null_threshold)
    delimiter, quotechar = _detect_dialect(text)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)

    header: list[str] | None = None
    header_line = 0
    data: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if not fields:
            continue
        if header is None:
            header = [name.strip() for name in fields]
            header_line = start
        else:
            data.append((start, fields))

    if header is None:
        return {
            "dialect": {"delimiter": delimiter, "quotechar": quotechar},
            "header_line": 0,
            "rows": 0,
            "columns": [],
            "anomalies": [],
        }

    anomalies: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, name in enumerate(header):
        if name in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "detail": f"column {index} repeats header name {name!r}",
                }
            )
        seen.add(name)

    width = len(header)
    for line, fields in data:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "detail": f"expected {width} fields, got {len(fields)}",
                }
            )

    row_count = len(data)
    columns: list[dict[str, Any]] = []
    column_types: list[str] = []
    for index, name in enumerate(header):
        values = [fields[index] if index < len(fields) else "" for _, fields in data]
        null_count = sum(_is_null(v) for v in values)
        present = [v.strip() for v in values if not _is_null(v)]
        kinds = [_cell_kind(v) for v in present]
        column_type = _column_type(kinds)
        column_types.append(column_type)
        low, high = _bounds(column_type, values)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        columns.append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(present)),
                "min": low,
                "max": high,
            }
        )
        if row_count and null_rate >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": header_line,
                    "detail": f"column {name!r} null rate {null_rate} >= {high_null_threshold}",
                }
            )

    for line, fields in data:
        for index, value in enumerate(fields[:width]):
            column_type = column_types[index]
            if _is_null(value) or column_type in ("string", "empty"):
                continue
            if not _conforms(column_type, _cell_kind(value)):
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "detail": f"column {header[index]!r} expects {column_type}, got {value.strip()!r}",
                    }
                )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], a["detail"]))
    return {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header_line": header_line,
        "rows": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }


def to_json(report: dict[str, Any]) -> str:
    """Serialize a report from :func:`profile_csv` to deterministic JSON."""
    return json.dumps(report, sort_keys=True, indent=2, ensure_ascii=True)
