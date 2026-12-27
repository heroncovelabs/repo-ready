"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.

Dialect
-------
The delimiter is chosen from ``,``, ``;``, tab and ``|`` as the candidate
that splits the first non-blank line into the most fields; ties go to the
earlier candidate.  An explicit ``delimiter`` skips detection.

Schema
------
The first non-blank record is the header.  Data rows whose field count
differs from the header are reported as ragged and excluded from profiling.
Blank lines are ignored.  Cells are stripped of surrounding whitespace; a
cell is null when it is empty or one of ``NA``, ``N/A``, ``NULL`` or
``None`` (case-insensitive).

Each non-null cell is classified as ``int``, ``float``, ``bool``
(``true``/``false``), ``iso_date`` (``YYYY-MM-DD``) or ``string``.  A
column's type is its most common cell type, where ints count towards
``float`` when the column also holds floats; ties go to the earlier type in
that list, and an all-null column is ``string``.  ``min`` and ``max`` are
taken over the cells that conform to the column type (ints conform to
``float``, every cell conforms to ``string``); dates are reported as ISO
strings.  ``distinct_count`` counts distinct non-null cell values.

Anomalies
---------
``ragged_rows``
    Rows whose field count differs from the header's.
``duplicate_headers``
    Header names used by more than one column, with their 1-based positions.
``high_null_columns``
    Columns whose null rate is at least ``high_null_threshold``, with the
    lines of their null cells.  Columns are only flagged when there is at
    least one data row.
``type_drift``
    Non-null cells that do not conform to their column's type.

All line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at the line where it starts.
Columns are listed in header order and every anomaly list is sorted by
position, so equal input always yields an identical report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOLS = {"true": True, "false": False}


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    """Return the type name of a stripped, non-null cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOLS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(cell_type: str, column_type: str) -> bool:
    if column_type == "string" or cell_type == column_type:
        return True
    return cell_type == "int" and column_type == "float"


def _convert(value: str, column_type: str) -> int | float | bool | str:
    """Convert a conforming cell to a comparable value of ``column_type``."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOLS[value.lower()]
    return value  # ISO dates sort correctly as strings.


def _column_type(cell_types: list[str]) -> str:
    counts = Counter(cell_types)
    if not counts:
        return "string"
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(TYPES, key=lambda name: (counts[name], -TYPES.index(name)))


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best, best_count = CANDIDATE_DELIMITERS[0], 0
    for candidate in CANDIDATE_DELIMITERS:
        fields = next(csv.reader([first_line], delimiter=candidate), [])
        if len(fields) > best_count:
            best, best_count = candidate, len(fields)
    return best


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if len(fields) > 1 or (fields and fields[0].strip()):
            records.append((start, [field.strip() for field in fields]))
    return records


def _duplicate_headers(header: list[str], line: int) -> list[dict]:
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    return [
        {"name": name, "line": line, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, header = records[0]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    anomalies["duplicate_headers"] = _duplicate_headers(header, header_line)

    rows = []
    for line, fields in records[1:]:
        if len(fields) == len(header):
            rows.append((line, fields))
        else:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(fields)}
            )
    report["row_count"] = len(rows)

    for index, name in enumerate(header):
        position = index + 1
        null_lines = []
        cells = []  # (line, value, cell_type) for non-null cells
        for line, fields in rows:
            value = fields[index]
            if _is_null(value):
                null_lines.append(line)
            else:
                cells.append((line, value, _classify(value)))

        column_type = _column_type([cell_type for _, _, cell_type in cells])
        bounds = []
        for line, value, cell_type in cells:
            if _conforms(cell_type, column_type):
                bounds.append(_convert(value, column_type))
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "position": position,
                        "value": value,
                        "expected": column_type,
                        "actual": cell_type,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "position": position,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "column": name,
                    "position": position,
                    "null_rate": null_rate,
                    "lines": null_lines,
                }
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["position"]))
    return report
