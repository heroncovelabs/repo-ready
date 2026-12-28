"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (uses :mod:`csv` only).  :func:`profile_csv` takes CSV
text and returns a JSON-serializable report:

- ``columns``: one entry per header column, in header order, with the inferred
  ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), the
  ``null_rate``, ``null_count``, ``distinct_count`` and ``min``/``max`` bounds.
  Bounds are taken only from values that fit the column type; an empty column
  or one with no typed values has ``None`` bounds.
- ``findings``: data-quality anomalies, each with an exact 1-based ``line``:
  ``ragged_row`` (wrong number of fields), ``duplicate_header`` (a repeated
  header name, reported on the header line), ``high_null_column`` (null rate
  at or above ``high_null_threshold``, reported on the header line) and
  ``type_drift`` (a value that does not fit its column's inferred type).

The inferred type of a column is the most specific type that fits every
non-empty value; if no single type fits, the column is ``string``.  Values
are compared with the stripped text of each cell.  The line numbers refer to
the physical lines of the input, counting from 1 at the header.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Callable
from datetime import date

__all__ = [
    "CsvProfileError",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "FINDING_KINDS",
    "COLUMN_TYPES",
    "profile_csv",
]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

#: Finding kinds reported by :func:`profile_csv`.
FINDING_KINDS = (
    "ragged_row",
    "duplicate_header",
    "high_null_column",
    "type_drift",
)

#: Column types, from most to least specific.
COLUMN_TYPES = ("bool", "int", "float", "iso_date", "string")

_BOOL_WORDS = {
    "true": True,
    "false": False,
    "yes": True,
    "no": False,
}


class CsvProfileError(ValueError):
    """Raised for malformed profiler input (bad text, header or threshold)."""


def _parse_int(value: str) -> int:
    if not value or value.strip() != value:
        raise ValueError(value)
    return int(value)


def _parse_float(value: str) -> float:
    if not value or value.strip() != value:
        raise ValueError(value)
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(value)
    return result


def _parse_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered not in _BOOL_WORDS:
        raise ValueError(value)
    return _BOOL_WORDS[lowered]


def _parse_date(value: str) -> date:
    if len(value) != 10:
        raise ValueError(value)
    return date.fromisoformat(value)


def _parse_string(value: str) -> str:
    return value


_PARSERS: dict[str, Callable[[str], object]] = {
    "bool": _parse_bool,
    "int": _parse_int,
    "float": _parse_float,
    "iso_date": _parse_date,
    "string": _parse_string,
}


def _fits(kind: str, value: str) -> bool:
    try:
        _PARSERS[kind](value)
    except ValueError:
        return False
    return True


def _infer_type(values: list[str]) -> str:
    """Return the dominant type of the non-empty values.

    The dominant type is the most specific type (in ``bool, int, float,
    iso_date`` order) that fits the largest share of the non-empty values; a
    tie goes to the more specific type.  Values that do not fit it are drift.
    The column is ``string`` when no typed value fits a majority of values.
    """
    present = [v for v in values if v != ""]
    if not present:
        return "string"
    best_kind = "string"
    best_count = len(present) / 2
    for kind in ("bool", "int", "float", "iso_date"):
        count = sum(1 for v in present if _fits(kind, v))
        if count > best_count:
            best_kind, best_count = kind, count
    return best_kind


def _bounds(kind: str, values: list[str]) -> tuple[object, object]:
    """Min and max over the values that fit ``kind``; ``(None, None)`` if none."""
    if kind == "bool":
        return None, None
    parsed = []
    for value in values:
        if value == "" or not _fits(kind, value):
            continue
        parsed.append(_PARSERS[kind](value))
    if not parsed:
        return None, None
    if kind == "iso_date":
        return min(parsed).isoformat(), max(parsed).isoformat()
    return min(parsed), max(parsed)


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise CsvProfileError("high_null_threshold must be a number")
    if not 0 <= threshold <= 1:
        raise CsvProfileError("high_null_threshold must be between 0 and 1")
    return float(threshold)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The first record is the header.  Raises :class:`CsvProfileError` when
    ``text`` is not a string, is empty or has no header, when ``delimiter`` is
    not a single character, or when ``high_null_threshold`` is not a number in
    ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise CsvProfileError("text must be a string")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise CsvProfileError("delimiter must be a single character")
    threshold = _validate_threshold(high_null_threshold)
    if not text.strip():
        raise CsvProfileError("CSV text is empty")

    reader = csv.reader(io.StringIO(text), delimiter=delimiter, strict=False)
    records: list[tuple[int, list[str]]] = []
    for row in reader:
        records.append((reader.line_num, row))
    records = [(line, row) for line, row in records if row]
    if not records:
        raise CsvProfileError("CSV text has no header")

    header_line, header = records[0]
    header = [name.strip() for name in header]
    if not any(header):
        raise CsvProfileError("CSV header is empty")
    width = len(header)

    findings: list[dict] = []
    seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in seen:
            findings.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "message": (
                        f"header {name!r} repeats column {seen[name] + 1} "
                        f"as column {index + 1}"
                    ),
                }
            )
        else:
            seen[name] = index

    body = records[1:]
    columns_values: list[list[str]] = [[] for _ in range(width)]
    body_cells: list[tuple[int, list[str]]] = []
    for line, row in body:
        if len(row) != width:
            findings.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "message": (
                        f"row has {len(row)} fields, header has {width}"
                    ),
                }
            )
            continue
        cells = [cell.strip() for cell in row]
        body_cells.append((line, cells))
        for index, cell in enumerate(cells):
            columns_values[index].append(cell)

    columns = []
    total_rows = len(body_cells)
    types = []
    for index, name in enumerate(header):
        values = columns_values[index]
        kind = _infer_type(values)
        types.append(kind)
        null_count = sum(1 for v in values if v == "")
        null_rate = round(null_count / total_rows, 6) if total_rows else 0.0
        distinct_count = len({v for v in values if v != ""})
        low, high = _bounds(kind, values)
        columns.append(
            {
                "name": name,
                "index": index,
                "type": kind,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": distinct_count,
                "min": low,
                "max": high,
            }
        )
        if total_rows and null_rate >= threshold and null_count > 0:
            findings.append(
                {
                    "kind": "high_null_column",
                    "line": header_line,
                    "column": name,
                    "message": (
                        f"column {name!r} is {null_rate:.2%} null "
                        f"(threshold {threshold:.2%})"
                    ),
                }
            )

    for line, cells in body_cells:
        for index, cell in enumerate(cells):
            if cell == "" or types[index] == "string":
                continue
            if not _fits(types[index], cell):
                findings.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": header[index],
                        "message": (
                            f"value {cell!r} does not fit column "
                            f"{header[index]!r} of type {types[index]}"
                        ),
                    }
                )

    findings.sort(key=lambda f: (f["line"], FINDING_KINDS.index(f["kind"])))
    return {
        "rows": total_rows,
        "columns": columns,
        "findings": findings,
        "clean": not findings,
    }
