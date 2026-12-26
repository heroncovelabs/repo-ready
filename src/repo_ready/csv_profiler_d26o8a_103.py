"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`).  :func:`profile_csv` takes CSV text and
returns a JSON-serialisable mapping with:

- ``dialect``: the delimiter, quote character and line terminator style
  detected with :class:`csv.Sniffer` (falling back to ``,`` and ``"``);
- ``columns``: one entry per header column, in header order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), ``null_rate``, ``distinct_count`` and ``min``/``max`` bounds
  over the non-null values;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift rows, each carrying an exact 1-based ``line`` number (the
  physical line in the source text, counting the header as line 1).

Type inference per column: a column is ``int`` when every non-null value is
an integer, ``float`` when every non-null value is a number, ``bool`` when
every non-null value is one of ``true/false/yes/no`` (case-insensitive),
``iso_date`` when every non-null value is an ISO ``YYYY-MM-DD`` date,
otherwise ``string``.  A column of only ``0``/``1`` is ``int``.
Columns with no non-null values are ``string``.

Type drift: the column type is the most specific type that at least
``DRIFT_MAJORITY`` of its non-null values satisfy; each non-null value that
does not satisfy the inferred type is reported as a ``type_drift`` anomaly
with its line number.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from datetime import date
from typing import Any

__all__ = [
    "COLUMN_TYPES",
    "HIGH_NULL_RATE",
    "DRIFT_MAJORITY",
    "profile_csv",
]

#: Column types from most to least specific (``string`` is the fallback).
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

#: A column whose null rate is at least this value is reported as high-null.
HIGH_NULL_RATE = 0.5

#: Minimum share of non-null values a non-string type must cover to be
#: inferred for a column; the rest of the values are reported as drift.
DRIFT_MAJORITY = 0.8

_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_BOOL_VALUES = frozenset({"true", "false", "yes", "no"})
_NULL_VALUES = frozenset({""})


def _is_null(value: str) -> bool:
    return value.strip() in _NULL_VALUES


def _is_int(value: str) -> bool:
    return bool(_INT_RE.match(value.strip()))


def _is_float(value: str) -> bool:
    return bool(_FLOAT_RE.match(value.strip()))


def _is_bool(value: str) -> bool:
    return value.strip().lower() in _BOOL_VALUES


def _is_iso_date(value: str) -> bool:
    text = value.strip()
    if not _DATE_RE.match(text):
        return False
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


_CHECKS = {
    "int": _is_int,
    "float": _is_float,
    "bool": _is_bool,
    "iso_date": _is_iso_date,
}


def _sniff_dialect(text: str) -> dict[str, str]:
    """Return delimiter, quote character and line terminator for ``text``.

    ``csv.Sniffer`` is tried on a sample of the text; when it cannot decide
    (single column, ambiguous input) the defaults ``,`` and ``"`` are used.
    """
    if "\r\n" in text:
        terminator = "\r\n"
    elif "\n" in text:
        terminator = "\n"
    elif "\r" in text:
        terminator = "\r"
    else:
        terminator = "\n"
    delimiter, quotechar = ",", '"'
    sample = text[:65536]
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = sniffed.delimiter
        quotechar = sniffed.quotechar or '"'
    except csv.Error:
        pass
    return {
        "delimiter": delimiter,
        "quotechar": quotechar,
        "lineterminator": terminator,
    }


def _read_rows(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(1-based start line, cells)`` for every non-blank CSV record.

    The start line is read from :attr:`csv.reader.line_num` before each
    record, so multi-line quoted fields still report the line they begin on.
    Records that are entirely empty (blank lines) are skipped.
    """
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            cells = next(reader)
        except StopIteration:
            break
        if not cells:
            continue
        records.append((start, cells))
    return records


def _infer_type(values: list[str]) -> str:
    """Return the most specific type covering ``DRIFT_MAJORITY`` of ``values``.

    ``values`` are the non-null cells.  ``int`` is tested before ``float`` so
    a column of ``0``/``1`` is ``int``, not ``bool``.
    """
    if not values:
        return "string"
    for type_name in ("int", "float", "bool", "iso_date"):
        check = _CHECKS[type_name]
        matched = sum(1 for value in values if check(value))
        if matched / len(values) >= DRIFT_MAJORITY:
            return type_name
    return "string"


def _convert(value: str, type_name: str) -> Any:
    text = value.strip()
    if type_name == "int":
        return int(text)
    if type_name == "float":
        return float(text)
    if type_name == "bool":
        return text.lower() in {"true", "yes"}
    if type_name == "iso_date":
        return date.fromisoformat(text).isoformat()
    return text


def _bounds(values: list[str], type_name: str) -> tuple[Any, Any]:
    """Return ``(min, max)`` over the conforming non-null values.

    Numeric columns return numbers, ``bool`` columns return booleans and all
    other columns return strings (ISO dates order correctly as text).
    Returns ``(None, None)`` when no value conforms.
    """
    check = _CHECKS.get(type_name)
    converted = [
        _convert(value, type_name)
        for value in values
        if check is None or check(value)
    ]
    if not converted:
        return None, None
    return min(converted), max(converted)


def _profile_column(
    name: str, index: int, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Profile one column; return its report and its type-drift anomalies.

    ``cells`` holds ``(line, raw value)`` for every analysed row (nulls
    included); ``row_count`` is the number of analysed rows.
    """
    values = [value for _, value in cells]
    non_null = [value for value in values if not _is_null(value)]
    null_count = len(values) - len(non_null)
    type_name = _infer_type(non_null)
    check = _CHECKS.get(type_name)
    low, high = _bounds(non_null, type_name)
    report = {
        "name": name,
        "index": index,
        "type": type_name,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 4) if row_count else 0.0,
        "distinct_count": len({value.strip() for value in non_null}),
        "min": low,
        "max": high,
    }
    drift = []
    if check is not None:
        for line, value in cells:
            if not _is_null(value) and not check(value):
                drift.append({"line": line, "column": name, "value": value.strip(), "expected": type_name})
    return report, drift


def _duplicate_header_anomalies(header: list[str], line: int) -> list[dict[str, Any]]:
    """Report every header name after its first occurrence."""
    seen: dict[str, int] = {}
    anomalies = []
    for index, name in enumerate(header):
        key = name.strip()
        if key in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": line,
                    "column": key,
                    "index": index,
                    "first_index": seen[key],
                }
            )
        else:
            seen[key] = index
    return anomalies


def profile_csv(text: str) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-ready report.

    The first non-blank record is the header.  Data records whose cell count
    differs from the header are reported as ``ragged_row`` and excluded from
    column statistics.  Anomalies are sorted by ``(line, kind, column)``.

    Raises :class:`TypeError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    dialect = _sniff_dialect(text)
    records = _read_rows(text, dialect)
    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    width = len(header)
    anomalies: list[dict[str, Any]] = _duplicate_header_anomalies(header, header_line)

    rows: list[tuple[int, list[str]]] = []
    for line, cells in records[1:]:
        if len(cells) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(cells),
                }
            )
        else:
            rows.append((line, cells))

    row_count = len(rows)
    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, cells[index]) for line, cells in rows]
        report, drift = _profile_column(name, index, cells, row_count)
        columns.append(report)
        anomalies.extend({"kind": "type_drift", **item} for item in drift)
        if row_count and report["null_rate"] >= HIGH_NULL_RATE:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": header_line,
                    "column": name,
                    "null_rate": report["null_rate"],
                }
            )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], str(a.get("column", ""))))
    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
