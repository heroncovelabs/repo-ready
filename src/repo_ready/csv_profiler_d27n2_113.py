"""Profile CSV text: dialect, column types, null/distinct stats and anomalies.

The profiler reads CSV text with the standard :mod:`csv` module only and
produces a JSON-serializable report.  Every line number is a 1-based physical
line of the input; a record that spans several physical lines is reported at
the line where it starts.  Blank lines are skipped and do not count as rows.

Column types are one of ``int``, ``float``, ``bool``, ``iso_date`` or
``string``.  A non-empty cell is classified on its own; the column type is the
most common cell type.  Ties are broken towards the more general type
(``string`` first).  Once a column holds a float, its int cells count as
float.  Non-empty cells whose effective type differs from the column type are
type drift.

Findings:

* ``ragged_rows``: a data row whose cell count differs from the header.
* ``duplicate_headers``: a header name that occurs more than once.
* ``high_null_columns``: a column whose null rate reaches the threshold.
* ``type_drift``: a non-empty cell that does not match its column type.

A cell is empty when it is blank after stripping whitespace.  Cells missing
from a short row count as empty cells of that row.  Extra cells of a long row
belong to no column and are ignored by the column statistics.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import math
import re
from collections import Counter
from collections.abc import Iterator
from typing import Any

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "DELIMITER_CANDIDATES",
    "TYPE_NAMES",
    "detect_delimiter",
    "profile_csv",
    "to_json",
]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
TYPE_NAMES = ("int", "float", "bool", "iso_date", "string")

# Tie-break order for the column type: lower value means more general.
_TYPE_PRIORITY = {"string": 0, "float": 1, "int": 2, "iso_date": 3, "bool": 4}

_INT_RE = re.compile(r"[+-]?[0-9]+", re.ASCII)
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)


def _classify(value: str) -> str:
    """Return the type name of one non-empty, stripped cell value."""
    if _INT_RE.fullmatch(value):
        try:
            int(value)
        except ValueError:  # too many digits to convert; treat as non-int
            pass
        else:
            return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _typed(value: str, type_name: str) -> Any:
    """Convert a cell already known to match ``type_name`` for min/max bounds."""
    if type_name == "int":
        return int(value)
    if type_name == "float":
        return float(value)
    if type_name == "bool":
        return value.lower() == "true"
    # ISO dates in YYYY-MM-DD form and plain strings compare correctly as text.
    return value


def _column_type(counts: Counter) -> str:
    """Pick the most common effective type; ties go to the more general type."""
    if not counts:
        return "string"
    return max(counts, key=lambda t: (counts[t], -_TYPE_PRIORITY[t]))


def detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the first non-blank line most.

    Ties keep the earlier entry of :data:`DELIMITER_CANDIDATES`.  When no
    candidate splits the line, ``","`` is returned.
    """
    first = next((line for line in text.splitlines() if line.strip()), "")
    best, best_count = ",", 1
    for candidate in DELIMITER_CANDIDATES:
        fields = next(csv.reader([first], delimiter=candidate), [])
        if len(fields) > best_count:
            best, best_count = candidate, len(fields)
    return best


def _records(text: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(start_line, fields)`` for every non-blank CSV record.

    A record is blank when the line is empty or holds only whitespace.  A
    line of delimiters is a record whose cells are all empty.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    while True:
        before = reader.line_num
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {before + 1}: {exc}") from exc
        if row and not (len(row) == 1 and not row[0].strip()):
            yield before + 1, row


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic report dictionary.

    The first non-blank record is the header.  Empty input yields a report with
    no columns, ``header_line`` of ``None`` and no findings.  ``delimiter`` is
    detected with :func:`detect_delimiter` when omitted.  A column is
    high-null when ``null_rate >= high_null_threshold``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = detect_delimiter(text)

    header: list[str] | None = None
    header_line: int | None = None
    data: list[tuple[int, list[str]]] = []
    ragged: list[dict[str, Any]] = []

    for line, row in _records(text, delimiter):
        cells = [cell.strip() for cell in row]
        if header is None:
            header, header_line = cells, line
            continue
        data.append((line, cells))

    header = header or []
    width = len(header)
    for line, cells in data:
        if len(cells) != width:
            ragged.append({"line": line, "expected": width, "actual": len(cells)})

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        empty_lines: list[int] = []
        present: list[tuple[int, str]] = []
        for line, cells in data:
            if index >= len(cells) or cells[index] == "":
                empty_lines.append(line)
            else:
                present.append((line, cells[index]))

        raw_types = [_classify(value) for _, value in present]
        has_float = "float" in raw_types
        effective = ["float" if t == "int" and has_float else t for t in raw_types]
        column_type = _column_type(Counter(effective))

        conforming = []
        for (line, value), eff in zip(present, effective):
            if eff == column_type:
                conforming.append(_typed(value, column_type))
            else:
                drift.append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected_type": column_type,
                        "actual_type": eff,
                    }
                )

        null_count = len(empty_lines)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_count / len(data) if data else 0.0,
                "distinct_count": len({value for _, value in present}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
                "header_line": header_line,
                "empty_lines": empty_lines,
            }
        )

    name_columns: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        name_columns.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "columns": indexes, "header_line": header_line}
        for name, indexes in name_columns.items()
        if len(indexes) > 1
    ]

    high_null = [
        {
            "name": col["name"],
            "index": col["index"],
            "null_rate": col["null_rate"],
            "header_line": header_line,
            "empty_lines": col["empty_lines"],
        }
        for col in columns
        if col["null_rate"] >= high_null_threshold
    ]

    drift.sort(key=lambda item: (item["line"], item["index"]))

    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": header_line,
        "row_count": len(data),
        "columns": columns,
        "findings": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }


def to_json(report: dict[str, Any]) -> str:
    """Serialize a report with sorted keys so equal reports give equal text."""
    return json.dumps(report, sort_keys=True, indent=2)
