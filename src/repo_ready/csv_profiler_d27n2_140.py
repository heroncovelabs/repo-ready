"""Profile CSV text: dialect, column types, null rates and data-quality findings.

Pure standard library (:mod:`csv`).  :func:`profile_csv` takes CSV text and
returns a JSON-serialisable mapping.  The result is deterministic: columns
follow header order and every finding list is sorted by line, then column.

Lines are 1-based physical line numbers.  A record that spans several lines
(quoted newlines) is reported at the line where it starts.  Fully blank lines
are skipped but still counted.  The first non-blank record is the header; all
later non-blank records are data rows.

Cells
-----
A cell is *null* when it is empty or whitespace only.  A data row shorter than
the header is padded with null cells at its own line, so its missing cells
count as empty.  Cells beyond the header width are ignored for column
statistics; the row is reported as ragged instead.

Column type
-----------
Each non-null cell (stripped) is classified as ``bool`` (``true``/``false``,
any case), ``int``, ``float`` (finite decimal), ``iso_date`` (``YYYY-MM-DD``
that is a real date) or ``string``.  The most common type decides the column
type.  Once a column holds a float, its ints count as floats.  On a tie the
more general type wins, in the order ``string > float > int > iso_date >
bool``.  A column with no non-null cells is typed ``string``.

Every other non-null cell is *type drift* and is reported with its line, even
in a short column: in ``1, 2, x, 3`` the ``x`` is drift.  A column with
``int`` cells and a ``float`` dominant type does not drift on those ints.

Findings
--------
- ``ragged_rows``: data rows whose width differs from the header;
- ``duplicate_headers``: header names that occur more than once (compared
  after stripping), with every column index and the header line;
- ``high_null_columns``: columns whose null rate is at least
  ``high_null_threshold`` and that hold at least one null, with the header
  line and the lines of all null cells;
- ``type_drift``: cells that differ from their column's type.

Dialect
-------
When no ``delimiter`` is given, the one of ``,``, ``;``, tab or ``|`` that
splits the first non-blank line into the most fields is used (ties and no
split fall back to ``,``).
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = [
    "COLUMN_TYPES",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "profile_csv",
]

COLUMN_TYPES: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

# Tie-break order: higher rank wins when counts are equal.
_GENERALITY = {"string": 4, "float": 3, "int": 2, "iso_date": 1, "bool": 0}
_SNIFF_DELIMITERS = ",;\t|"

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate that splits the first non-blank line into most fields."""
    first = next((line for line in text.splitlines() if line.strip()), "")
    best, best_fields = ",", 1
    for candidate in _SNIFF_DELIMITERS:
        fields = next(csv.reader([first], delimiter=candidate), [])
        if len(fields) > best_fields:
            best, best_fields = candidate, len(fields)
    return best


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(type, python_value)`` for one stripped non-null cell."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _INT_RE.match(value):
        try:
            return "int", int(value)
        except ValueError:  # absurdly long digit strings
            return "string", value
    if _FLOAT_RE.match(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
        return "string", value
    if _DATE_RE.match(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if fields:
            records.append((start, fields))
    return records


def _empty_profile(delimiter: str) -> dict[str, Any]:
    return {
        "delimiter": delimiter,
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "findings": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serialisable report.

    ``high_null_threshold`` is the null rate (0 to 1, inclusive) at or above
    which a column is reported as high-null.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if isinstance(high_null_threshold, bool) or not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")

    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    if not records:
        return _empty_profile(delimiter)

    header_line, header = records[0]
    data = records[1:]
    row_count = len(data)
    width = len(header)

    ragged_rows = [
        {"line": line, "expected": width, "actual": len(fields)}
        for line, fields in data
        if len(fields) != width
    ]

    # Duplicate headers
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name.strip(), []).append(index)
    duplicate_headers = [
        {"name": name, "columns": indexes, "line": header_line}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []

    for index, name in enumerate(header):
        # Missing cells of short rows are padded with empty values at their line.
        cells = [
            (line, fields[index] if index < len(fields) else "")
            for line, fields in data
        ]
        null_lines = [line for line, raw in cells if not raw.strip()]
        present = [(line, raw.strip()) for line, raw in cells if raw.strip()]
        classified = [(line, value, *_classify(value)) for line, value in present]

        kinds = [kind for _, _, kind, _ in classified]
        has_float = "float" in kinds
        # Ints count as floats once the column holds a float.
        effective = ["float" if has_float and kind == "int" else kind for kind in kinds]
        counts = Counter(effective)
        column_type = max(counts, key=lambda kind: (counts[kind], _GENERALITY[kind])) if counts else "string"

        conforming: list[Any] = []
        for (line, value, kind, py_value), eff in zip(classified, effective):
            if eff != column_type:
                drift.append({
                    "line": line,
                    "column": index,
                    "name": name,
                    "value": value,
                    "type": kind,
                    "expected_type": column_type,
                })
                continue
            conforming.append(float(py_value) if column_type == "float" else py_value)

        if column_type == "bool":
            minimum = maximum = None
        elif conforming:
            minimum, maximum = min(conforming), max(conforming)
        else:
            minimum = maximum = None

        null_rate = len(null_lines) / row_count if row_count else 0.0
        column = {
            "index": index,
            "name": name,
            "type": column_type,
            "non_null_count": len(present),
            "null_count": len(null_lines),
            "null_rate": round(null_rate, 6),
            "distinct_count": len({value for _, value in present}),
            "min": minimum,
            "max": maximum,
        }
        columns.append(column)

        if null_lines and null_rate >= high_null_threshold:
            high_null.append({
                "index": index,
                "name": name,
                "header_line": header_line,
                "null_count": len(null_lines),
                "row_count": row_count,
                "null_rate": round(null_rate, 6),
                "empty_lines": null_lines,
            })

    ragged_rows.sort(key=lambda item: item["line"])
    duplicate_headers.sort(key=lambda item: item["columns"][0])
    drift.sort(key=lambda item: (item["line"], item["column"]))

    return {
        "delimiter": delimiter,
        "header_line": header_line,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "findings": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
