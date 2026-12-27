"""Profile CSV text: dialect, per-column types, null/distinct stats and data-quality issues.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report:

* ``delimiter``: the dialect delimiter (given, or sniffed from ``,;\\t|``).
* ``row_count``: number of data rows (the header and blank lines excluded).
* ``columns``: one entry per header column, in header order, with ``type``
  (``bool``, ``int``, ``float``, ``iso_date`` or ``string``), ``null_count``,
  ``null_rate``, ``distinct_count`` and ``min``/``max`` bounds.

Cell rules: a cell is null when it is empty after stripping whitespace or when
the row is shorter than the header.  A column is ``int``/``float``/``bool``/
``iso_date`` when every non-null cell is of that type (``int`` and ``float``
join to ``float``); otherwise it is ``string``.  Bounds are numeric for numeric
columns, lexicographic for ``iso_date`` and ``string`` columns, and ``None``
for ``bool`` and for columns without values.

Issues (``issues`` list, deterministic order):

* ``duplicate_header``: a header name occurs more than once.
* ``ragged_row``: a data row has a different number of fields than the header.
* ``type_drift``: a non-null cell whose family (number, bool, iso_date or
  string) differs from the column's dominant family.  Only columns whose
  dominant family is not ``string`` are checked.
* ``high_null``: a column whose null rate reaches the threshold.

Every row-level issue carries the exact 1-based physical line number where the
record starts.  Only the Python standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["HIGH_NULL_THRESHOLD", "profile_csv"]

HIGH_NULL_THRESHOLD = 0.5

_SNIFF_DELIMITERS = ",;\t|"
_FAMILY_ORDER = ("bool", "number", "iso_date", "string")
_FAMILY = {"bool": "bool", "int": "number", "float": "number", "iso_date": "iso_date", "string": "string"}
_INT_RE = re.compile(r"[+-]?[0-9]+", re.ASCII)
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)


def _cell_type(value: str) -> str:
    """Return the type of one non-empty, stripped cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float" if math.isfinite(float(value)) else "string"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(types: set[str]) -> str:
    """Join the cell types of a column into one column type."""
    if not types:
        return "string"
    if len(types) == 1:
        return next(iter(types))
    if types == {"int", "float"}:
        return "float"
    return "string"


def _bounds(column_type: str, values: list[str]) -> tuple[object, object]:
    """Return ``(min, max)`` of the non-null ``values`` for ``column_type``."""
    if column_type == "bool" or not values:
        return None, None
    if column_type == "int":
        keys: list = [int(v) for v in values]
    elif column_type == "float":
        keys = [float(v) for v in values]
    else:
        keys = values
    return min(keys), max(keys)


def _sniff_delimiter(text: str) -> str:
    """Sniff the delimiter from a sample of ``text``; fall back to ``,``."""
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows: list[tuple[int, list[str]]] = []
    previous = 0
    for fields in reader:
        start = previous + 1
        previous = reader.line_num
        if fields:
            rows.append((start, fields))
    return rows


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` must be a single character; when ``None`` it is sniffed from
    ``,;\\t|``.  ``high_null_threshold`` must lie in ``[0, 1]``.  Empty input
    yields a report with no columns and no issues.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if isinstance(high_null_threshold, bool) or not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    report: dict = {"delimiter": delimiter, "row_count": 0, "columns": [], "issues": []}
    rows = _read_rows(text, delimiter)
    if not rows:
        return report

    header_line, header = rows[0]
    data = rows[1:]
    report["row_count"] = len(data)

    counts = Counter(header)
    duplicates = [
        {
            "kind": "duplicate_header",
            "line": header_line,
            "column": name,
            "indices": [i for i, h in enumerate(header) if h == name],
        }
        for name in dict.fromkeys(header)
        if counts[name] > 1
    ]

    row_issues: list[tuple[int, int, dict]] = []
    for line, fields in data:
        if len(fields) != len(header):
            row_issues.append(
                (line, -1, {"kind": "ragged_row", "line": line, "expected": len(header), "actual": len(fields)})
            )

    columns: list[dict] = []
    high_null: list[dict] = []
    for index, name in enumerate(header):
        present: list[tuple[int, str, str]] = []
        null_count = 0
        for line, fields in data:
            if index >= len(fields):
                null_count += 1
                continue
            value = fields[index].strip()
            if not value:
                null_count += 1
                continue
            present.append((line, value, _cell_type(value)))

        column_type = _column_type({cell_type for _, _, cell_type in present})
        family_counts = Counter(_FAMILY[cell_type] for _, _, cell_type in present)
        dominant = (
            max(family_counts, key=lambda f: (family_counts[f], -_FAMILY_ORDER.index(f)))
            if family_counts
            else "string"
        )
        if dominant != "string":
            for line, _, cell_type in present:
                if _FAMILY[cell_type] != dominant:
                    row_issues.append(
                        (
                            line,
                            index,
                            {"kind": "type_drift", "line": line, "column": name, "expected": dominant, "actual": cell_type},
                        )
                    )

        null_rate = null_count / len(data) if data else 0.0
        low, high = _bounds(column_type, [value for _, value, _ in present])
        columns.append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": low,
                "max": high,
            }
        )
        if data and null_rate >= high_null_threshold:
            high_null.append({"kind": "high_null", "line": None, "column": name, "null_rate": null_rate})

    row_issues.sort(key=lambda item: (item[0], item[1]))
    report["columns"] = columns
    report["issues"] = duplicates + [issue for _, _, issue in row_issues] + high_null
    return report
