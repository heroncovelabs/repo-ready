"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank row is the header; every later non-blank row is
a data row.  Blank (empty or whitespace-only) lines are skipped but still
counted, so every reported line number is the exact 1-based physical line on
which a row starts.

Dialect
-------
Unless a ``delimiter`` is given, it is chosen from ``,``, ``;``, tab and ``|``
by counting occurrences in the first non-blank line; ties go to the earlier
candidate and a line with none of them falls back to ``,``.

Cell types
----------
Cells are stripped of surrounding whitespace.  An empty cell, a cell missing
from a short row, or one of ``na``, ``n/a``, ``nan``, ``null`` and ``none``
(case-insensitive) is null.  Other cells are classified, in order, as
``bool`` (``true``/``false``), ``int``, ``float``, ``iso_date``
(``YYYY-MM-DD`` naming a real calendar date) or ``string``.

Column profile
--------------
A column's type is its most common non-null cell type, where ``int`` cells
count towards ``float`` when the column also has ``float`` cells.  Ties go to
the earlier type in :data:`TYPES`; an all-null column is ``string``.  Each
profile has ``null_count``, ``null_rate`` (rounded to 6 places), the number of
distinct non-null values, and ``min``/``max`` over the values matching the
column type (numbers, booleans, ISO date strings or lexicographic strings).

Anomalies
---------
``duplicate_headers``
    Header names (after stripping) used by more than one column.
``ragged_rows``
    Data rows whose field count differs from the header's.
``high_null_columns``
    Columns whose null rate is at least ``null_threshold``, with the lines of
    their null cells.
``type_drift``
    Non-null cells whose type is incompatible with their column's type.

The report contains only dicts, lists, strings, numbers, booleans and
``None``; columns are listed in header order and anomalies by line, then
column, so identical input always yields an identical report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPES", "classify_cell", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
DELIMITER_CANDIDATES = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_cell(value: str) -> str | None:
    """Return the type name of a cell, or ``None`` when it is null."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _detect_delimiter(line: str) -> str:
    counts = [line.count(candidate) for candidate in DELIMITER_CANDIDATES]
    best = max(counts)
    return DELIMITER_CANDIDATES[counts.index(best)] if best else ","


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every row that is not blank."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows = []
    next_line = 1
    for fields in reader:
        if len(fields) > 1 or (fields and fields[0].strip()):
            rows.append((next_line, fields))
        next_line = reader.line_num + 1
    return rows


def _compatible(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _column_type(type_counts: Counter) -> str:
    counts = Counter(type_counts)
    if counts["int"] and counts["float"]:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(TYPES, key=lambda name: (counts[name], -TYPES.index(name)))


def _convert(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if delimiter is None:
        first_line = next((line for line in text.splitlines() if line.strip()), "")
        delimiter = _detect_delimiter(first_line)
    rows = _read_rows(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not rows:
        return report

    header_line, header = rows[0]
    data_rows = rows[1:]
    names = [name.strip() for name in header]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(data_rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "columns": indexes, "line": header_line}
            )

    # cells[i] holds (line, stripped value, type) for every data row.
    cells: list[list[tuple[int, str, str | None]]] = [[] for _ in names]
    for line, fields in data_rows:
        if len(fields) != len(names):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(names), "actual": len(fields)}
            )
        for index in range(len(names)):
            value = fields[index].strip() if index < len(fields) else ""
            cells[index].append((line, value, classify_cell(value)))

    drift = []
    for index, name in enumerate(names):
        column_cells = cells[index]
        column_type = _column_type(Counter(t for _, _, t in column_cells if t is not None))
        null_lines = [line for line, _, cell_type in column_cells if cell_type is None]
        values = [
            _convert(value, column_type)
            for _, value, cell_type in column_cells
            if cell_type is not None and _compatible(cell_type, column_type)
        ]
        null_rate = round(len(null_lines) / len(column_cells), 6) if column_cells else 0.0
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({v for _, v, t in column_cells if t is not None}),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        )
        if column_cells and null_rate >= null_threshold:
            anomalies["high_null_columns"].append(
                {"index": index, "name": name, "null_rate": null_rate, "lines": null_lines}
            )
        for line, value, cell_type in column_cells:
            if cell_type is not None and not _compatible(cell_type, column_type):
                drift.append(
                    {
                        "line": line,
                        "index": index,
                        "name": name,
                        "value": value,
                        "expected": column_type,
                        "actual": cell_type,
                    }
                )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["index"]))
    return report
