"""Profile CSV text: dialect, per-column types/stats and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module only and
returns a JSON-serializable report:

* ``dialect``: the delimiter (sniffed from the text unless given) and quote char.
* ``row_count``: number of data rows that were profiled (ragged rows excluded).
* ``columns``: one entry per header column, in header order, with ``type``
  (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), ``null_count``,
  ``null_rate``, ``distinct_count``, and ``min``/``max`` bounds.
* ``issues``: anomalies sorted by line number, then kind and column name.
  Kinds are ``duplicate_header``, ``ragged_row``, ``type_drift`` and
  ``high_null_column``.  Row-level issues carry the exact 1-based ``line`` where
  the record starts; column-level issues have ``line`` set to ``None``.

Rules:

* A blank cell (empty or whitespace only) is null.  Cells are stripped before
  typing.
* A column takes the dominant type of its non-null cells: ``int`` and ``float``
  count together as numeric, and the group covering more than half of the
  non-null cells sets the type (``int``, or ``float`` if any cell is a float;
  ``bool``; ``iso_date``).  Otherwise, including all-null, it is ``string``.
* ``type_drift`` is reported for each non-null cell that does not conform to a
  typed (non-``string``) column.  ``string`` columns never drift.  Bounds use
  only the conforming cells.
* Blank lines are skipped.  Rows whose width differs from the header are
  ``ragged_row`` issues and are not profiled.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re

__all__ = ["profile_csv"]

_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_SNIFF_DELIMITERS = ",;\t|"


def _cell_type(value: str) -> str:
    """Return the type name of a stripped, non-empty cell value."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.match(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(cell_types: list[str]) -> str:
    """Return the dominant type of the non-null cell types of a column.

    ``int`` and ``float`` count together as numeric.  The column takes the
    dominant group when it covers more than half of the non-null cells;
    otherwise it is ``string``.
    """
    total = len(cell_types)
    if not total:
        return "string"
    groups = {
        "numeric": sum(t in ("int", "float") for t in cell_types),
        "bool": cell_types.count("bool"),
        "iso_date": cell_types.count("iso_date"),
    }
    for group, count in groups.items():
        if count * 2 > total:
            if group == "numeric":
                return "float" if "float" in cell_types else "int"
            return group
    return "string"


def _conforms(found: str, col_type: str) -> bool:
    """Return True when a cell type fits the column type."""
    return col_type == "string" or found == col_type or (col_type == "float" and found == "int")


def _sniff_delimiter(text: str) -> str:
    """Return the delimiter detected by :class:`csv.Sniffer`, defaulting to ','."""
    sample = text[:4096]
    if not sample.strip():
        return ","
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _bounds(col_type: str, values: list[str]) -> tuple[object, object]:
    """Return ``(min, max)`` for the non-null stripped values of a column."""
    if not values or col_type == "bool":
        return None, None
    if col_type == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if col_type == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    # iso_date strings sort chronologically; string columns sort lexically.
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` is sniffed from the text when ``None``.  A column is reported
    as ``high_null_column`` when its null rate is strictly greater than
    ``high_null_threshold``.

    Raises:
        TypeError: ``text`` is not a ``str``.
        ValueError: ``delimiter`` is not a single character, the threshold is
            outside ``[0, 1]``, or the CSV is malformed.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if isinstance(high_null_threshold, bool) or not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")

    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": 0,
        "columns": [],
        "issues": [],
    }

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    header_line = 0
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            cells = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {start}: {exc}") from exc
        if not cells:
            continue
        if header is None:
            header = cells
            header_line = start
        else:
            records.append((start, cells))

    if header is None:
        return report

    issues: list[dict] = []
    seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in seen:
            issues.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "detail": (
                        f"column {index + 1} repeats '{name}' "
                        f"first seen at column {seen[name] + 1}"
                    ),
                }
            )
        else:
            seen[name] = index

    data: list[tuple[int, list[str]]] = []
    for line, cells in records:
        if len(cells) != len(header):
            issues.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "detail": f"expected {len(header)} fields, got {len(cells)}",
                }
            )
        else:
            data.append((line, cells))

    row_count = len(data)
    report["row_count"] = row_count

    columns: list[dict] = []
    for index, name in enumerate(header):
        cells = [(line, row[index].strip()) for line, row in data]
        non_null = [(line, value) for line, value in cells if value]
        cell_types = {line: _cell_type(value) for line, value in non_null}
        col_type = _column_type([cell_types[line] for line, _ in non_null])
        null_count = row_count - len(non_null)
        null_rate = null_count / row_count if row_count else 0.0
        conforming = [v for line, v in non_null if _conforms(cell_types[line], col_type)]
        low, high = _bounds(col_type, conforming)

        for line, value in non_null:
            found = cell_types[line]
            if not _conforms(found, col_type):
                issues.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "detail": f"expected {col_type}, got {found} ('{value}')",
                    }
                )

        if null_rate > high_null_threshold:
            issues.append(
                {
                    "kind": "high_null_column",
                    "line": None,
                    "column": name,
                    "detail": f"null rate {null_rate:.4f} exceeds {high_null_threshold}",
                }
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": col_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in non_null}),
                "min": low,
                "max": high,
            }
        )

    issues.sort(key=lambda i: (i["line"] or 0, i["kind"], i["column"] or ""))
    report["columns"] = columns
    report["issues"] = issues
    return report
