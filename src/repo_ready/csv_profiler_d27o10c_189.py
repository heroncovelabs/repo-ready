"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank row is the header; every later non-blank
row is a data row.  Blank (empty or whitespace-only) lines are skipped.

Dialect
-------
Unless ``delimiter`` is given, it is chosen from ``,``, ``;``, ``\\t`` and
``|`` as the candidate occurring most often in the first non-blank line (ties
go to the earlier candidate; no candidate at all means ``,``).

Values
------
Cells are stripped of surrounding whitespace.  A cell is *null* when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive).
Every other cell has exactly one type:

``int``      ``[+-]?digits``
``float``    a finite decimal or exponent literal such as ``1.5`` or ``2e3``
``bool``     ``true``, ``false``, ``yes`` or ``no`` (case-insensitive)
``iso_date`` a valid calendar date written ``YYYY-MM-DD``
``string``   anything else

Columns
-------
A column's type is the most common type among its non-null cells, where
``int`` cells count as ``float`` once the column holds any ``float`` cell.
A tie between different types, or a column without non-null cells, yields
``string``.  Cells that do not conform to the column type (``int`` conforms
to ``float``; everything conforms to ``string``) are *type drift*.

Each column reports its 1-based ``index``, ``name``, ``type``, ``null_count``,
``null_rate`` (nulls over data rows, rounded to 6 places, ``0.0`` with no
rows), ``distinct_count`` (distinct non-null values) and ``min``/``max`` over
conforming cells (numbers for ``int``/``float``, booleans for ``bool``, ISO
strings for ``iso_date``, lexicographic for ``string``; ``None`` when empty).
Cells missing from short rows count as null; extra cells are ignored.

Anomalies
---------
``ragged_rows``        data rows whose field count differs from the header
``duplicate_headers``  header names repeating an earlier header name
``high_null_columns``  columns whose ``null_rate`` exceeds ``null_threshold``
``type_drift``         cells that do not conform to their column type

Line numbers are 1-based physical lines where the row starts, so quoted
fields spanning several lines are accounted for.  Columns are listed in
header order and anomalies are sorted by line then column, so the report is
deterministic and JSON-serializable.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPES", "profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOLS = {"true": True, "yes": True, "false": False, "no": False}


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _value_type(value: str) -> str:
    """Return the type name of a stripped, non-null cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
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


def _conforms(value_type: str, column_type: str) -> bool:
    if column_type == "string" or value_type == column_type:
        return True
    return value_type == "int" and column_type == "float"


def _column_type(type_counts: Counter) -> str:
    counts = Counter(type_counts)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    ranked = [(n, t) for t, n in counts.items() if n]
    if not ranked:
        return "string"
    best = max(n for n, _ in ranked)
    leaders = [t for n, t in ranked if n == best]
    return leaders[0] if len(leaders) == 1 else "string"


def _bound_key(value: str, column_type: str):
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOLS[value.lower()]
    return value


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first_line.count(c) for c in DELIMITER_CANDIDATES]
    best = max(counts)
    return DELIMITER_CANDIDATES[counts.index(best)] if best else ","


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, stripped_cells)`` for every non-blank row."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        cells = [cell.strip() for cell in row]
        if cells != [] and cells != [""]:
            rows.append((start_line, cells))
    return rows


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    rows = _read_rows(text, delimiter)
    report = {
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
    if not rows:
        return report

    header_line, header = rows[0]
    data = rows[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(data)

    first_index: dict[str, int] = {}
    for index, name in enumerate(header, start=1):
        if name in first_index:
            anomalies["duplicate_headers"].append(
                {
                    "line": header_line,
                    "column": index,
                    "name": name,
                    "first_column": first_index[name],
                }
            )
        else:
            first_index[name] = index

    for line, cells in data:
        if len(cells) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(cells)}
            )

    drift = []
    for index, name in enumerate(header, start=1):
        cells = [
            (line, row[index - 1] if index <= len(row) else "")
            for line, row in data
        ]
        typed = [(line, v, _value_type(v)) for line, v in cells if not _is_null(v)]
        column_type = _column_type(Counter(t for _, _, t in typed))
        conforming = []
        for line, value, value_type in typed:
            if _conforms(value_type, column_type):
                conforming.append(value)
            else:
                drift.append(
                    {
                        "line": line,
                        "column": index,
                        "name": name,
                        "expected": column_type,
                        "actual": value_type,
                        "value": value,
                    }
                )
        null_count = len(cells) - len(typed)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0
        bounds = [_bound_key(v, column_type) for v in conforming]
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v for _, v, _ in typed}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if null_rate > null_threshold:
            anomalies["high_null_columns"].append(
                {"column": index, "name": name, "null_rate": null_rate}
            )

    anomalies["type_drift"] = sorted(drift, key=lambda d: (d["line"], d["column"]))
    return report
