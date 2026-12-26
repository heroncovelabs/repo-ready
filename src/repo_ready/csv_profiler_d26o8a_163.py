"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are ignored.

Dialect
-------
The delimiter is sniffed from ``,``, ``;``, tab and ``|`` (falling back to
``,``) unless one is passed explicitly.

Column profile
--------------
Each cell is stripped of surrounding whitespace.  Empty cells, the tokens
``null``, ``none``, ``na`` and ``n/a`` (case-insensitive) and cells missing
from short rows count as nulls.  A non-null cell is classified as:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     a finite decimal or exponent number such as ``1.5`` or ``2e3``
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

The column type is the most common cell type, where ``int`` and ``float``
cells count together as numeric (``float`` if any cell is a float).  Ties
resolve to ``string``, and an all-null column is ``string``.  ``min`` and
``max`` cover the cells that conform to the column type: numbers for numeric
columns, booleans for ``bool``, and ISO strings or plain strings otherwise.

Anomalies
---------
``ragged_rows``        data rows whose field count differs from the header
``duplicate_headers``  header names that occur more than once
``high_null_columns``  columns whose null rate is at least ``null_threshold``
``type_drift``         cells whose type does not conform to the column type

Line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at its first line.  The report is
a plain dict of JSON-serializable values, with columns in header order and
anomalies in line/column order, so equal inputs give equal reports.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the type of a single cell, or ``None`` if it is null."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float" if math.isfinite(float(text)) else "string"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:8192], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields and any(field.strip() for field in fields):
            records.append((start_line, fields))
    return records


def _column_type(type_counts: Counter) -> str:
    numeric = type_counts["int"] + type_counts["float"]
    scores = {
        "float" if type_counts["float"] else "int": numeric,
        "bool": type_counts["bool"],
        "iso_date": type_counts["iso_date"],
    }
    best = max(scores, key=lambda name: scores[name])
    if scores[best] == 0 or scores[best] <= type_counts["string"]:
        return "string"
    if list(scores.values()).count(scores[best]) > 1:
        return "string"
    return best


def _conforms(cell_type: str, column_type: str) -> bool:
    if column_type == "string" or cell_type == column_type:
        return True
    return column_type == "float" and cell_type == "int"


def _bound_value(text: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict]]:
    """Profile one column given its ``(line, cell)`` pairs; return drift too."""
    typed = []
    for line, cell in cells:
        text = cell.strip()
        cell_type = classify_value(text)
        if cell_type is not None:
            typed.append((line, text, cell_type))
    column_type = _column_type(Counter(cell_type for _, _, cell_type in typed))

    bounds = []
    drift = []
    for line, text, cell_type in typed:
        if _conforms(cell_type, column_type):
            bounds.append(_bound_value(text, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "position": position,
                    "expected": column_type,
                    "actual": cell_type,
                    "value": text,
                }
            )

    null_count = row_count - len(typed)
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({text for _, text, _ in typed}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text) if text.strip() else ","
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"', "header_line": None},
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

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["dialect"]["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]

    anomalies["ragged_rows"] = [
        {"line": line, "expected": len(header), "actual": len(fields)}
        for line, fields in rows
        if len(fields) != len(header)
    ]

    drift = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in rows if index < len(fields)]
        profile, column_drift = _profile_column(index + 1, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] >= null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "position": index + 1, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["position"]))
    return report
