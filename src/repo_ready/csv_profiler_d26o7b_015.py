"""Profile CSV text: column types, null rates, bounds and data-quality findings.

Pure standard library (``csv``, ``re``, ``datetime``).  :func:`profile_csv`
takes CSV text and returns a plain ``dict`` that ``json.dumps`` accepts.  The
same input always yields the same report.

Cell classification (after surrounding whitespace is stripped):

- ``null``: an empty cell, or a cell missing from a ragged short row;
- ``bool``: ``true`` or ``false`` in any letter case;
- ``int``: an optionally signed run of digits;
- ``float``: a decimal or exponent number such as ``1.5``, ``-.5`` or ``2e3``;
- ``iso_date``: a calendar date in ``YYYY-MM-DD`` form;
- ``string``: anything else.

Column type: the most common type among the non-null cells decides.  When a
column holds a float, its int cells count as float.  Ties go to the earlier
type in the order int, float, bool, iso_date, string.  A column with no
non-null cells is typed ``string``.

Every other non-null cell is type drift and gets a finding with its line.
Drift is not thresholded: in ``1, 2, x, 3`` the ``x`` is drift.

Line numbers are 1-based physical line numbers of the record start, so a
quoted cell that spans lines is reported at the line where its record begins.
Blank lines are skipped and do not count as rows.  The first non-blank record
is the header.

Findings, sorted by line, rule and column index:

``ragged_row`` (line)
    A data row whose cell count differs from the header.  Missing cells count
    as null; extra cells are ignored for statistics.
``duplicate_header`` (line 1)
    A header name that occurs more than once.  Every column with that name is
    still profiled, by index.
``type_drift`` (line)
    A non-null cell whose type differs from its column's type.
``high_null_column`` (no line)
    A column whose null rate is at least ``high_null_threshold``.

Bounds: ``min`` and ``max`` cover the conforming cells of ``int``, ``float``,
``iso_date`` and ``string`` columns, compared as numbers, dates or strings.
``bool`` columns and columns with no conforming cells report ``None``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_RULE_ORDER = {"ragged_row": 0, "duplicate_header": 1, "type_drift": 2, "high_null_column": 3}

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    """Return the type name of a stripped, non-empty cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            return "iso_date" if _dt.date.fromisoformat(value) else "string"
        except ValueError:
            return "string"
    return "string"


def _decide_type(counts: Counter) -> str:
    """Pick the dominant type from non-null type counts."""
    merged = Counter(counts)
    if merged.get("float") and merged.get("int"):
        merged["float"] += merged.pop("int")
    best = None
    for name in TYPE_ORDER:
        if merged.get(name, 0) and (best is None or merged[name] > merged[best]):
            best = name
    return best or "string"


def _conforms(cell_type: str, dominant: str) -> bool:
    return cell_type == dominant or (dominant == "float" and cell_type == "int")


def _parsed(value: str, dominant: str) -> Any:
    """Return the comparable value of a conforming cell, or ``None``."""
    if dominant == "int":
        return int(value)
    if dominant == "float":
        return float(value)
    if dominant == "iso_date":
        return _dt.date.fromisoformat(value)
    if dominant == "string":
        return value
    return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, _dt.date):
        return value.isoformat()
    return value


def _records(text: str, delimiter: str, quotechar: str):
    """Yield ``(start_line, row)`` for each non-blank CSV record."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quotechar=quotechar,
    )
    previous_end = 0
    while True:
        start = previous_end + 1
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {start}: {exc}") from exc
        previous_end = reader.line_num
        if row:
            yield start, row


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    quotechar: str = '"',
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serialisable report.

    The report holds ``dialect``, ``row_count``, ``column_count``,
    ``columns`` (in header order) and ``findings`` (sorted).  Raises
    :class:`TypeError` for non-string input, :class:`ValueError` for a bad
    delimiter, quotechar or threshold, and for malformed CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not (isinstance(delimiter, str) and len(delimiter) == 1):
        raise ValueError("delimiter must be a single character")
    if not (isinstance(quotechar, str) and len(quotechar) == 1):
        raise ValueError("quotechar must be a single character")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    records = list(_records(text, delimiter, quotechar))
    dialect = {"delimiter": delimiter, "quotechar": quotechar}
    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "findings": [],
        }

    header_line, header_row = records[0]
    names = [cell.strip() for cell in header_row]
    ncols = len(names)
    data = records[1:]
    findings: list[dict[str, Any]] = []

    # Duplicate header names, one finding per name.
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            findings.append(
                {
                    "rule": "duplicate_header",
                    "line": header_line,
                    "name": name,
                    "indices": indices,
                    "message": f"header name {name!r} occurs {len(indices)} times",
                }
            )

    # Per-column cell classification.
    cells: list[list[tuple[int, str, str | None]]] = [[] for _ in range(ncols)]
    for line, row in data:
        if len(row) != ncols:
            findings.append(
                {
                    "rule": "ragged_row",
                    "line": line,
                    "expected": ncols,
                    "actual": len(row),
                    "message": f"row has {len(row)} cells, header has {ncols}",
                }
            )
        for index in range(ncols):
            value = row[index].strip() if index < len(row) else ""
            if value == "":
                cells[index].append((line, "", None))
            else:
                cells[index].append((line, value, _classify(value)))

    row_count = len(data)
    columns: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        column_cells = cells[index]
        non_null = [(line, value, kind) for line, value, kind in column_cells if kind is not None]
        null_count = row_count - len(non_null)
        type_counts = Counter(kind for _, _, kind in non_null)
        dominant = _decide_type(type_counts)

        bounds_values = []
        for line, value, kind in non_null:
            if _conforms(kind, dominant):
                bounds_values.append(_parsed(value, dominant))
            else:
                findings.append(
                    {
                        "rule": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected": dominant,
                        "actual": kind,
                        "message": f"value {value!r} is {kind}, column is {dominant}",
                    }
                )

        if dominant == "bool" or not bounds_values:
            low = high = None
        else:
            low, high = min(bounds_values), max(bounds_values)

        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        if row_count and null_rate >= high_null_threshold:
            findings.append(
                {
                    "rule": "high_null_column",
                    "line": None,
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                    "message": f"column {name!r} is {null_rate:.0%} null",
                }
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": dominant,
                "non_null_count": len(non_null),
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in non_null}),
                "min": _jsonable(low),
                "max": _jsonable(high),
                "type_counts": {kind: type_counts[kind] for kind in TYPE_ORDER if type_counts[kind]},
            }
        )

    findings.sort(
        key=lambda f: (
            f["line"] or 0,
            _RULE_ORDER[f["rule"]],
            f.get("index", -1),
        )
    )
    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": ncols,
        "columns": columns,
        "findings": findings,
    }
