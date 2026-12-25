"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`json`).

:func:`profile_csv` takes CSV text and returns a JSON-serialisable dict with:

- ``dialect``: the delimiter, quote character and whether a header row is used;
- ``columns``: one entry per header column, in header order, each with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  ``null_count``, ``null_rate``, ``distinct_count`` and ``min``/``max`` bounds
  (numeric for numeric columns, ISO strings for date columns, lexicographic
  for string columns, ``None`` when a column has no non-null values);
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number of the CSV record) and ``detail``. Kinds are:
  ``ragged_row`` (cell count differs from the header), ``duplicate_header``
  (a header name repeats; reported once per repeated occurrence),
  ``high_null_column`` (null rate at or above ``HIGH_NULL_RATE``) and
  ``type_drift`` (a value does not fit the column's inferred type).

Type inference: each non-empty value is classified as the narrowest of
``int``, ``float``, ``bool``, ``iso_date`` that fits it, else ``string``.
The column type is the most common of these classes (ties go to the
broader type). Empty cells are nulls and do not affect the type. A column
with no non-null values is typed ``string``.

Type drift: every non-null value that does not fit the chosen column type
is reported as ``type_drift`` at its line. For example, a column of
integers with one ``three`` has type ``int`` and reports drift at the line
of ``three``.
"""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from datetime import date

__all__ = [
    "HIGH_NULL_RATE",
    "TYPES",
    "profile_csv",
    "to_json",
]

#: A column whose null rate is at or above this value is flagged.
HIGH_NULL_RATE = 0.5

#: Column types from narrowest to broadest.
TYPES = ("bool", "int", "float", "iso_date", "string")

_BOOL_VALUES = frozenset({"true", "false"})
_ANOMALY_KINDS = ("ragged_row", "duplicate_header", "high_null_column", "type_drift")


def _is_int(value: str) -> bool:
    try:
        int(value)
    except ValueError:
        return False
    return "_" not in value


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return "_" not in value


def _is_bool(value: str) -> bool:
    return value.strip().lower() in _BOOL_VALUES


def _is_iso_date(value: str) -> bool:
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


#: Fit checks used for drift detection, keyed by type.
_FITS = {
    "bool": _is_bool,
    "int": _is_int,
    "float": _is_float,
    "iso_date": _is_iso_date,
    "string": lambda value: True,
}


def _classify(value: str) -> str:
    """Return the narrowest type that fits a single non-null value."""
    for name in ("int", "float", "bool", "iso_date"):
        if _FITS[name](value):
            return name
    return "string"


def _choose_type(values: list[str]) -> str:
    """Pick the column type: the most common narrowest fit, ties to the broader type."""
    counts = Counter(_classify(value) for value in values)
    best = max(counts.values())
    # TYPES is ordered narrowest first, so scan from the broadest end to break ties upward.
    for name in reversed(TYPES):
        if counts.get(name, 0) == best:
            return name
    return "string"


def _bounds(column_type: str, values: list[str]) -> tuple[object, object]:
    """Return (min, max) of conforming values; ``(None, None)`` when there are none."""
    if not values or column_type == "bool":
        return None, None
    if column_type == "int":
        numbers = [int(value) for value in values]
        return min(numbers), max(numbers)
    if column_type == "float":
        numbers = [float(value) for value in values]
        return min(numbers), max(numbers)
    # iso_date strings sort chronologically; string columns sort lexicographically.
    return min(values), max(values)


def _dialect(text: str) -> dict[str, object]:
    """Sniff the delimiter among common candidates; fall back to a comma."""
    sample = text[:4096]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    return {"delimiter": delimiter, "quotechar": '"', "header": True}


def profile_csv(text: str) -> dict[str, object]:
    """Profile CSV ``text`` whose first record is the header.

    Blank lines are skipped. Line numbers are 1-based physical line numbers
    of the record start. Missing cells in short rows count as nulls; cells
    beyond the header width are ignored for column statistics.

    Raises :class:`TypeError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    dialect = _dialect(text)
    reader = csv.reader(io.StringIO(text), delimiter=dialect["delimiter"])

    header: list[str] = []
    header_line = 0
    rows: list[tuple[int, list[str]]] = []  # (line, stripped cells) for data rows
    anomalies: list[dict[str, object]] = []

    for record in _records(reader):
        line, cells = record
        if not header:
            header = [cell.strip() for cell in cells]
            header_line = line
            continue
        rows.append((line, [cell.strip() for cell in cells]))

    if not header:
        return {
            "dialect": dialect,
            "row_count": 0,
            "columns": [],
            "anomalies": [],
        }

    width = len(header)
    seen: Counter[str] = Counter()
    for name in header:
        seen[name] += 1
        if seen[name] > 1:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "detail": f"header name {name!r} repeats",
            })

    for line, cells in rows:
        if len(cells) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "detail": f"expected {width} cells, got {len(cells)}",
            })

    columns: list[dict[str, object]] = []
    row_count = len(rows)
    for index, name in enumerate(header):
        cells_with_line = [
            (line, cells[index] if index < len(cells) else "")
            for line, cells in rows
        ]
        present = [(line, value) for line, value in cells_with_line if value]
        values = [value for _, value in present]
        column_type = _choose_type(values) if values else "string"
        fits = _FITS[column_type]
        conforming = []
        for line, value in present:
            if fits(value):
                conforming.append(value)
            else:
                anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "detail": f"column {name!r} is {column_type}, value {value!r} does not fit",
                })
        null_count = row_count - len(present)
        null_rate = round(null_count / row_count, 4) if row_count else 0.0
        if row_count and null_rate >= HIGH_NULL_RATE:
            anomalies.append({
                "kind": "high_null_column",
                "line": header_line,
                "detail": f"column {name!r} null rate {null_rate}",
            })
        low, high = _bounds(column_type, conforming)
        columns.append({
            "name": name,
            "index": index,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len(set(values)),
            "min": low,
            "max": high,
        })

    anomalies.sort(key=lambda a: (a["line"], _ANOMALY_KINDS.index(a["kind"]), a["detail"]))
    return {
        "dialect": dialect,
        "row_count": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }


def _records(reader: csv.reader) -> list[tuple[int, list[str]]]:
    """Return non-blank records with the 1-based line where each one starts."""
    records: list[tuple[int, list[str]]] = []
    previous = 0
    for cells in reader:
        start = previous + 1
        previous = reader.line_num
        if cells:
            records.append((start, cells))
    return records


def to_json(report: dict[str, object]) -> str:
    """Serialise a profile report to deterministic, indented JSON."""
    return json.dumps(report, indent=2, sort_keys=True)
