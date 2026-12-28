"""Profile CSV text: dialect, per-column types and statistics, and anomalies.

Only the Python standard library is used.  Records are read with :mod:`csv`
and every reported line number is the 1-based physical line on which the
record starts.  Blank lines are skipped but still counted.

Column types are one of ``int``, ``float``, ``bool``, ``iso_date`` or
``string``.  A column is ``int`` or ``float`` when all its non-null values are
numeric (``float`` if any value is a float), otherwise it takes the single
type of its values, otherwise ``string``.  A missing or whitespace-only cell is
null.  Cells are stripped before classification.

Anomalies reported:

* ``ragged_rows``: data rows whose cell count differs from the header.  Missing
  cells in short rows count as null; extra cells in long rows are ignored.
* ``duplicate_headers``: header names that appear more than once.
* ``high_null_columns``: columns whose null rate is above the threshold.
* ``type_drift``: values whose type differs from the column's dominant type
  (``int`` values are accepted in ``float`` columns).

The report is a plain ``dict`` of JSON-serializable values, with columns listed
in header order.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from collections import Counter

__all__ = ["profile_csv"]

_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Return a deterministic profile report for CSV ``text``.

    ``delimiter`` is sniffed from the text when ``None``.  A column is
    high-null when its null rate is strictly greater than
    ``high_null_threshold`` (a number in ``[0, 1]``).

    Raises ``TypeError`` if ``text`` is not a ``str``, ``ValueError`` for a
    bad threshold or delimiter, or ``ValueError`` if the CSV is malformed.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if (
        isinstance(high_null_threshold, bool)
        or not isinstance(high_null_threshold, (int, float))
        or not 0 <= high_null_threshold <= 1
    ):
        raise ValueError("high_null_threshold must be a number between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    records = _read_records(text, delimiter)
    anomalies: dict[str, list] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    if not records:
        return {
            "dialect": {"delimiter": delimiter},
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": anomalies,
        }

    header_line, header = records[0]
    data = records[1:]
    width = len(header)

    seen: dict[str, list[int]] = {}
    for index, name in enumerate(header, 1):
        seen.setdefault(name, []).append(index)
    for name, positions in seen.items():
        if len(positions) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "line": header_line, "columns": positions}
            )

    for line, row in data:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )

    row_count = len(data)
    columns = []
    for index, name in enumerate(header):
        cells: list[tuple[int, str]] = []
        null_count = 0
        for line, row in data:
            value = row[index].strip() if index < len(row) else ""
            if value:
                cells.append((line, value))
            else:
                null_count += 1
        types = [_value_type(value) for _, value in cells]
        column_type = _column_type(types)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        values = [value for _, value in cells]
        columns.append(
            {
                "index": index + 1,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": _bound(column_type, values, min),
                "max": _bound(column_type, values, max),
            }
        )
        if null_rate > high_null_threshold:
            anomalies["high_null_columns"].append({"name": name, "null_rate": null_rate})
        anomalies["type_drift"].extend(
            _drift_rows(name, column_type, cells, types)
        )

    return {
        "dialect": {"delimiter": delimiter},
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous = 0
    try:
        for row in reader:
            start = previous + 1
            previous = reader.line_num
            if row:
                records.append((start, row))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc
    return records


def _value_type(value: str) -> str:
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(types: list[str]) -> str:
    present = set(types)
    if not present:
        return "string"
    if present <= {"int", "float"}:
        return "float" if "float" in present else "int"
    if len(present) == 1:
        return present.pop()
    return "string"


def _drift_rows(
    name: str, column_type: str, cells: list[tuple[int, str]], types: list[str]
) -> list[dict]:
    if not types:
        return []
    counts = Counter(types)
    dominant = min(counts, key=lambda t: (-counts[t], _TYPE_ORDER.index(t)))
    expected = "float" if column_type == "float" else dominant
    drift = []
    for (line, value), value_type in zip(cells, types):
        if value_type == expected or (expected == "float" and value_type == "int"):
            continue
        drift.append(
            {
                "line": line,
                "column": name,
                "expected": expected,
                "actual": value_type,
                "value": value,
            }
        )
    return drift


def _bound(column_type: str, values: list[str], pick):
    if not values or column_type == "bool":
        return None
    if column_type == "int":
        return pick(int(value) for value in values)
    if column_type == "float":
        return pick(float(value) for value in values)
    # string and iso_date: ISO dates sort chronologically as strings.
    return pick(values)
