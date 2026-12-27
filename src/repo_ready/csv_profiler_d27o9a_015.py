"""Profile CSV text: infer column types and report data-quality anomalies.

:func:`profile_csv` reads CSV text with the :mod:`csv` module (no third-party
packages) and returns a JSON-serializable report.

Columns
-------
Columns follow header order.  Each column has ``name``, ``index`` (0-based),
``type``, ``null_count``, ``null_rate``, ``distinct_count``, ``min`` and
``max``.

* A cell is *null* when it is empty after stripping whitespace.
* Non-null cells are classified as ``bool``, ``int``, ``float``, ``iso_date``
  (``YYYY-MM-DD`` that is a real calendar date) or ``string``.
* The column type is the dominant cell type.  A column holding only ``int``
  and ``float`` cells is ``float``.  Ties, and columns without non-null cells,
  are ``string``.
* ``min`` and ``max`` are taken over the cells that conform to the column
  type, converted to that type (ISO dates and strings stay as text).  They are
  ``None`` when no cell conforms.
* ``null_rate`` is ``null_count / row_count``.  Missing cells of a ragged row
  count as null; extra cells of a ragged row are ignored.

Issues
------
Each issue is a dict with ``kind``, 1-based ``line`` (``None`` for issues about
a whole column), ``column`` (name or ``None``) and ``message``.

``duplicate_header``
    A header name repeats; reported on the header line for every repeat.
``ragged_row``
    A data record has a different number of fields than the header.
``type_drift``
    A non-null cell whose type differs from a non-string column type.  An
    ``int`` cell in a ``float`` column is not drift.
``high_null``
    A column's null rate is greater than ``high_null_threshold``.

Blank lines are skipped.  Issues are sorted by line, then kind and column.
Only the Python standard library is used; results are deterministic.
"""

import csv
import datetime
import io
import math
import re
from collections import Counter

HIGH_NULL_THRESHOLD = 0.5

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    """Return the narrowest type name for a non-null, stripped cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float" if math.isfinite(float(value)) else "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(counts: Counter) -> str:
    """Return the column type for a Counter of cell type names."""
    if not counts:
        return "string"
    if counts.get("float") and set(counts) <= {"int", "float"}:
        return "float"
    top = max(counts.values())
    leaders = [kind for kind in TYPE_ORDER if counts.get(kind) == top]
    return leaders[0] if len(leaders) == 1 else "string"


def _convert(value: str, column_type: str):
    """Convert a conforming cell to a JSON-serializable Python value."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _issue(kind: str, line, column, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a deterministic report.

    The report has ``delimiter``, ``row_count`` (data records, excluding the
    header and blank lines), ``columns`` and ``issues``.

    Raises:
        TypeError: ``text`` is not a string.
        ValueError: ``delimiter`` is not one character, ``high_null_threshold``
            is outside ``[0, 1]``, or the CSV cannot be parsed.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    try:
        while True:
            start = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                break
            if row:
                records.append((start, row))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc

    if not records:
        return {"delimiter": delimiter, "row_count": 0, "columns": [], "issues": []}

    header_line, header = records[0]
    data = records[1:]
    width = len(header)
    row_count = len(data)
    issues = []

    for index, name in enumerate(header):
        if name in header[:index]:
            issues.append(
                _issue(
                    "duplicate_header",
                    header_line,
                    name,
                    f"duplicate header name {name!r} at column {index + 1}",
                )
            )

    present = [[] for _ in header]  # (line, stripped value) per non-null cell
    null_counts = [0] * width
    for line, row in data:
        if len(row) != width:
            issues.append(
                _issue(
                    "ragged_row",
                    line,
                    None,
                    f"expected {width} fields, found {len(row)}",
                )
            )
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            if value:
                present[index].append((line, value))
            else:
                null_counts[index] += 1

    columns = []
    for index, name in enumerate(header):
        cells = [(line, value, _classify(value)) for line, value in present[index]]
        column_type = _column_type(Counter(kind for _, _, kind in cells))

        conforming = []
        for line, value, kind in cells:
            if column_type == "string" or kind == column_type:
                conforming.append(value)
            elif column_type == "float" and kind == "int":
                conforming.append(value)
            else:
                issues.append(
                    _issue(
                        "type_drift",
                        line,
                        name,
                        f"value {value!r} is {kind}, column {name!r} is {column_type}",
                    )
                )

        converted = [_convert(value, column_type) for value in conforming]
        null_count = null_counts[index]
        null_rate = null_count / row_count if row_count else 0.0
        if row_count and null_rate > high_null_threshold:
            issues.append(
                _issue(
                    "high_null",
                    None,
                    name,
                    f"null rate {round(null_rate, 4)} exceeds {high_null_threshold}",
                )
            )

        columns.append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": round(null_rate, 4),
                "distinct_count": len({value for _, value in present[index]}),
                "min": min(converted) if converted else None,
                "max": max(converted) if converted else None,
            }
        )

    issues.sort(
        key=lambda issue: (
            issue["line"] is None,
            issue["line"] or 0,
            issue["kind"],
            str(issue["column"] or ""),
        )
    )
    return {
        "delimiter": delimiter,
        "row_count": row_count,
        "columns": columns,
        "issues": issues,
    }
