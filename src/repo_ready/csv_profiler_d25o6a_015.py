"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The public
entry point :func:`profile_csv` takes CSV text and returns a JSON-serializable
dict with:

- ``dialect``: the detected delimiter, quote character and line terminator
  style (``"\\n"``, ``"\\r\\n"`` or ``"\\r"``);
- ``header``: the list of header names, in column order;
- ``row_count``: the number of data rows (header excluded);
- ``columns``: one profile per column, in column order, each with ``name``,
  ``type`` (``int``, ``float``, ``bool``, ``iso_date``, ``string`` or
  ``empty``), ``null_count``, ``null_rate``, ``distinct_count``, ``min`` and
  ``max`` (bounds for numeric and ISO date columns, ``None`` otherwise);
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number in the source text) and ``detail``.

Anomaly kinds:

- ``ragged_row``: a data row whose field count differs from the header;
- ``duplicate_header``: a header name that appears more than once (reported
  once per extra occurrence, on the header line);
- ``high_null_column``: a column whose null rate is at least
  ``HIGH_NULL_RATE`` (reported on the header line);
- ``type_drift``: a data row whose value does not match the type inferred for
  its column (the column type is the most specific type that fits all of its
  non-null values, or ``string`` when none fits).

Empty cells are nulls.  Inference order from most to least specific is
``int``, ``float``, ``bool``, ``iso_date``, ``string``.  Booleans are the
literals ``true``/``false`` (case-insensitive).  A column whose values are all
null has type ``empty``.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

__all__ = [
    "HIGH_NULL_RATE",
    "TYPES",
    "profile_csv",
]

#: A column is reported as ``high_null_column`` when its null rate reaches this.
HIGH_NULL_RATE = 0.5

#: Column types in order from most to least specific.
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "false": False}


def _classify(value: str) -> str:
    """Return the most specific type name that fits one non-null value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _fits(value: str, column_type: str) -> bool:
    """Return whether ``value`` is acceptable for a column of ``column_type``."""
    if column_type == "string":
        return True
    if column_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if column_type == "float":
        return _FLOAT_RE.fullmatch(value) is not None or _INT_RE.fullmatch(value) is not None
    if column_type == "bool":
        return value.lower() in _BOOL_VALUES
    if column_type == "iso_date":
        return _classify(value) == "iso_date"
    raise ValueError(f"unknown column type: {column_type!r}")


def _detect_dialect(text: str) -> dict[str, str]:
    """Detect delimiter, quote character and line terminator of ``text``."""
    newline = "\r\n" if "\r\n" in text else ("\r" if "\r" in text else "\n")
    sample = text[:65536]
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter, quotechar = sniffed.delimiter, sniffed.quotechar or '"'
    except csv.Error:
        delimiter, quotechar = ",", '"'
    return {"delimiter": delimiter, "quotechar": quotechar, "lineterminator": newline}


def _record_rows(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for each CSV record, 1-based lines.

    ``reader.line_num`` is the physical line on which the record ends, so each
    record starts on the line after the previous record ended.  Quoted fields
    may span several physical lines.
    """
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: list[tuple[int, list[str]]] = []
    previous_end = 0
    for fields in reader:
        records.append((previous_end + 1, fields))
        previous_end = reader.line_num
    return records


def _anomaly(kind: str, line: int, detail: str) -> dict[str, Any]:
    return {"kind": kind, "line": line, "detail": detail}


def _column_type(values: list[str]) -> str:
    """Return the most specific type fitting at least half of ``values``.

    Requiring only a majority (rather than every value) lets a single stray
    value show up as ``type_drift`` instead of silently demoting the whole
    column to ``string``.  ``string`` always fits, so a result always exists.
    """
    for column_type in TYPES:
        fitting = sum(_fits(value, column_type) for value in values)
        if 2 * fitting >= len(values):
            return column_type
    raise AssertionError("unreachable: string fits every value")


def _profile_column(
    name: str,
    cells: list[tuple[int, str]],
    header_line: int,
    anomalies: list[dict[str, Any]],
) -> dict[str, Any]:
    """Profile one column from ``(line, stripped_value)`` cells.

    Appends ``type_drift`` and ``high_null_column`` anomalies to ``anomalies``.
    """
    total = len(cells)
    values = [(line, value) for line, value in cells if value != ""]
    null_count = total - len(values)
    null_rate = null_count / total if total else 0.0
    distinct_count = len({value for _, value in values})

    column_type = "empty"
    minimum: Any = None
    maximum: Any = None
    if values:
        texts = [value for _, value in values]
        column_type = _column_type(texts)
        if column_type != "string":
            for line, value in values:
                if not _fits(value, column_type):
                    anomalies.append(
                        _anomaly(
                            "type_drift",
                            line,
                            f"column {name!r} is {column_type}, found {value!r}",
                        )
                    )
        conforming = [value for value in texts if _fits(value, column_type)]
        if column_type == "int":
            numbers = [int(value) for value in conforming]
            minimum, maximum = min(numbers), max(numbers)
        elif column_type == "float":
            numbers = [float(value) for value in conforming]
            minimum, maximum = min(numbers), max(numbers)
        elif column_type == "iso_date":
            # Fixed-width ISO dates sort chronologically as strings.
            minimum, maximum = min(conforming), max(conforming)

    if total and null_rate >= HIGH_NULL_RATE:
        anomalies.append(
            _anomaly(
                "high_null_column",
                header_line,
                f"column {name!r} null rate {null_rate:.2f} >= {HIGH_NULL_RATE}",
            )
        )

    return {
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": distinct_count,
        "min": minimum,
        "max": maximum,
    }


def profile_csv(text: str) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  Blank lines are skipped but
    still counted in line numbers.  Ragged rows are reported and excluded from
    column statistics; ``row_count`` counts every data row.  Empty input gives
    an empty header, no columns and no anomalies.

    Raises :class:`TypeError` when ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    dialect = _detect_dialect(text)
    try:
        records = [(line, fields) for line, fields in _record_rows(text, dialect) if fields]
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from None

    anomalies: list[dict[str, Any]] = []
    if not records:
        return {
            "dialect": dialect,
            "header": [],
            "row_count": 0,
            "columns": [],
            "anomalies": anomalies,
        }

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    seen: set[str] = set()
    for name in header:
        if name in seen:
            anomalies.append(
                _anomaly("duplicate_header", header_line, f"header {name!r} appears more than once")
            )
        seen.add(name)

    width = len(header)
    data = records[1:]
    well_formed: list[tuple[int, list[str]]] = []
    for line, fields in data:
        if len(fields) != width:
            anomalies.append(
                _anomaly(
                    "ragged_row",
                    line,
                    f"expected {width} fields, found {len(fields)}",
                )
            )
        else:
            well_formed.append((line, [field.strip() for field in fields]))

    columns = [
        _profile_column(
            header[index],
            [(line, row[index]) for line, row in well_formed],
            header_line,
            anomalies,
        )
        for index in range(width)
    ]
    anomalies.sort(key=lambda item: (item["line"], item["kind"], item["detail"]))
    return {
        "dialect": dialect,
        "header": header,
        "row_count": len(data),
        "columns": columns,
        "anomalies": anomalies,
    }
