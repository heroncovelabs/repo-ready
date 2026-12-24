"""Profile CSV text: column types, null/distinct stats, bounds and data-quality issues.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module only and
returns a JSON-serializable report.  The first non-blank record is the header;
blank lines are skipped everywhere.  Cells are stripped of surrounding
whitespace, and a cell that is empty after stripping is null.

Column types are one of ``int``, ``float``, ``bool``, ``iso_date`` or
``string``.  A column whose non-null cells are all ``int`` is ``int``; a mix of
``int`` and ``float`` is ``float``; any other mix (or an all-null column) is
``string``.

Issues, each with a 1-based ``line`` where applicable:

* ``duplicate_header``: a header name repeats an earlier one.
* ``ragged_row``: a data row has a different number of cells than the header.
  Ragged rows are excluded from the column statistics.
* ``type_drift``: in a column whose non-null cells are mostly (more than half)
  numeric, boolean or date, a cell of another family.  Numeric family means
  ``int`` or ``float``.
* ``high_null``: a column whose null rate is strictly above the threshold.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_BOOL_VALUES = ("true", "false")
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(kind, parsed)`` for a non-null, stripped cell."""
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
        return "bool", lowered == "true"
    if _INT_RE.match(value):
        try:
            return "int", int(value)
        except ValueError:  # too many digits for int()
            return "string", value
    if _FLOAT_RE.match(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
        return "string", value
    if _DATE_RE.match(value):
        try:
            return "iso_date", _dt.date.fromisoformat(value)
        except ValueError:
            pass
    return "string", value


def _family(kind: str) -> str:
    return "numeric" if kind in ("int", "float") else kind


def _column_type(kinds: set[str]) -> str:
    if not kinds:
        return "string"
    if kinds <= {"int", "float"}:
        return "float" if "float" in kinds else "int"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "string"


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The report has the keys ``delimiter``, ``row_count`` (well-formed data
    rows), ``columns`` (in header order, each with ``name``, ``index``,
    ``type``, ``null_count``, ``null_rate``, ``distinct_count``, ``min`` and
    ``max``) and ``issues`` (line-based issues sorted by line, then type, then
    column index, followed by ``high_null`` issues in column order).

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``ValueError`` if
    ``delimiter`` is not a single character or ``high_null_threshold`` is not
    a number in ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if (
        isinstance(high_null_threshold, bool)
        or not isinstance(high_null_threshold, (int, float))
        or not 0 <= high_null_threshold <= 1
    ):
        raise ValueError("high_null_threshold must be a number between 0 and 1")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_end = 0
    for row in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        records.append((start, row))

    if not records:
        return {"delimiter": delimiter, "row_count": 0, "columns": [], "issues": []}

    header_line, header_row = records[0]
    names = [cell.strip() for cell in header_row]
    width = len(names)

    line_issues: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for index, name in enumerate(names):
        if name in seen_names:
            line_issues.append(
                {"type": "duplicate_header", "line": header_line, "index": index, "name": name}
            )
        else:
            seen_names.add(name)

    rows: list[tuple[int, list[str]]] = []
    for line, row in records[1:]:
        if len(row) != width:
            line_issues.append(
                {"type": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )
        else:
            rows.append((line, [cell.strip() for cell in row]))

    row_count = len(rows)
    columns: list[dict[str, Any]] = []
    high_null_issues: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        present = [(line, row[index]) for line, row in rows if row[index] != ""]
        classified = [(line, value, *_classify(value)) for line, value in present]
        kinds = {kind for _, _, kind, _ in classified}
        col_type = _column_type(kinds)

        null_count = row_count - len(present)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        distinct_count = len({value for _, value in present})

        lo: Any = None
        hi: Any = None
        if classified:
            if col_type == "string":
                values = [value for _, value, _, _ in classified]
            else:
                values = [parsed for _, _, _, parsed in classified]
            lo, hi = min(values), max(values)
            if col_type == "float":
                lo, hi = float(lo), float(hi)
            elif col_type == "iso_date":
                lo, hi = lo.isoformat(), hi.isoformat()

        families = Counter(_family(kind) for _, _, kind, _ in classified)
        dominant = next(
            (
                family
                for family, count in families.items()
                if family != "string" and count * 2 > len(classified)
            ),
            None,
        )
        if dominant is not None:
            for line, _, kind, _ in classified:
                if _family(kind) != dominant:
                    line_issues.append(
                        {
                            "type": "type_drift",
                            "line": line,
                            "index": index,
                            "column": name,
                            "expected": dominant,
                            "actual": kind,
                        }
                    )

        if null_rate > high_null_threshold:
            high_null_issues.append(
                {"type": "high_null", "column": name, "index": index, "null_rate": null_rate}
            )

        columns.append(
            {
                "name": name,
                "index": index,
                "type": col_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": distinct_count,
                "min": lo,
                "max": hi,
            }
        )

    line_issues.sort(key=lambda issue: (issue["line"], issue["type"], issue.get("index", -1)))
    return {
        "delimiter": delimiter,
        "row_count": row_count,
        "columns": columns,
        "issues": line_issues + high_null_issues,
    }
