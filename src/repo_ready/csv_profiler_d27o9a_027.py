"""Profile CSV text for column types, null rates and data-quality anomalies.

The profiler parses text with :mod:`csv` from the standard library only.

Per column it reports the inferred type (``int``, ``float``, ``bool``,
``iso_date`` or ``string``), the null count and rate, the distinct count of
non-null values and the min/max bounds.  Empty cells are nulls.

Anomalies carry exact 1-based physical line numbers:

* ``duplicate_header``: a header name repeats an earlier header (line of the
  header row).
* ``ragged_row``: a data row has a different number of cells than the header.
* ``high_null``: a column's null rate is above ``high_null_threshold`` (line of
  the header row).
* ``type_drift``: a cell whose type differs from the dominant type of a column
  that otherwise mixes types into ``string``.

Output is deterministic and JSON-serializable: columns are in header order and
anomalies are sorted by ``(line, kind, column)``.
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_CONVERTERS = {"int": int, "float": float, "iso_date": str, "string": str}


def _classify(value: str) -> str:
    """Return the type name of a non-empty, stripped cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: Counter) -> str:
    """Return the column type for the set of cell types seen in a column."""
    present = set(kinds)
    if not present:
        return "string"
    if len(present) == 1:
        return present.pop()
    if present <= {"int", "float"}:
        return "float"
    return "string"


def _sniff_delimiter(text: str) -> str:
    """Guess the delimiter from a sample of ``text``; fall back to a comma."""
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {start}: {exc}") from exc
        if row:
            records.append((start, row))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` is sniffed from the text when ``None``.  ``high_null_threshold``
    must be within ``[0, 1]``.  Short rows are padded with nulls for profiling;
    extra cells beyond the header are ignored for profiling.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if (
        isinstance(high_null_threshold, bool)
        or not isinstance(high_null_threshold, (int, float))
        or not 0 <= high_null_threshold <= 1
    ):
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    dialect = {"delimiter": delimiter, "quotechar": '"'}
    records = _read_records(text, delimiter)
    if not records:
        return {"dialect": dialect, "row_count": 0, "columns": [], "anomalies": []}

    header_line, header_row = records[0]
    names = [cell.strip() for cell in header_row]
    data = records[1:]
    anomalies: list[dict[str, Any]] = []

    seen: set[str] = set()
    for name in names:
        if name in seen:
            anomalies.append({"kind": "duplicate_header", "line": header_line, "column": name})
        seen.add(name)

    width = len(names)
    for line, row in data:
        if len(row) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )

    columns: list[dict[str, Any]] = []
    total = len(data)
    for index, name in enumerate(names):
        cells = [
            (line, row[index].strip() if index < len(row) else "") for line, row in data
        ]
        present = [(line, value) for line, value in cells if value]
        null_count = total - len(present)
        classes = [(line, value, _classify(value)) for line, value in present]
        kinds = Counter(kind for _, _, kind in classes)
        column_type = _column_type(kinds)

        if column_type == "string" and kinds:
            dominant = max((t for t in TYPE_ORDER if kinds[t]), key=lambda t: kinds[t])
            if dominant != "string":
                for line, value, kind in classes:
                    if kind != dominant:
                        anomalies.append(
                            {
                                "kind": "type_drift",
                                "line": line,
                                "column": name,
                                "expected": dominant,
                                "actual": kind,
                                "value": value,
                            }
                        )

        minimum = maximum = None
        convert = _CONVERTERS.get(column_type)
        if convert is not None and classes:
            converted = [convert(value) for _, value, _ in classes]
            minimum, maximum = min(converted), max(converted)

        null_rate = round(null_count / total, 6) if total else 0.0
        columns.append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in present}),
                "min": minimum,
                "max": maximum,
            }
        )
        if null_rate > high_null_threshold:
            anomalies.append(
                {"kind": "high_null", "line": header_line, "column": name, "null_rate": null_rate}
            )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], str(a.get("column", ""))))
    return {"dialect": dialect, "row_count": total, "columns": columns, "anomalies": anomalies}
