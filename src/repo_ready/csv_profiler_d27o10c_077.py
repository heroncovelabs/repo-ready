"""Profile CSV text: dialect, per-column schema, null rates and data-quality issues.

The profiler reads CSV text with the standard :mod:`csv` module only and
returns a plain, JSON-serializable ``dict``.  Results are deterministic: the
same input always yields the same report, columns are listed in header order
and every issue list is sorted by line number (then column position).

Line numbers are 1-based physical line numbers in the source text.  Blank
lines are skipped but still counted.  The first non-blank row is the header.

Column typing
-------------
Every non-null cell (whitespace-only cells are null) is classified as one of
``bool`` (``true``/``false``, any case), ``int``, ``float``, ``iso_date``
(``YYYY-MM-DD`` that is a real calendar date) or ``string``.  An ``int`` cell
counts as ``float`` once the column holds at least one ``float`` cell.  The
most common resulting type decides the column type; ties are broken by the
order of :data:`TYPE_PRIORITY` (``string`` is the most general).  A column
with only null cells is typed ``string``.

Every other non-null cell is *type drift* and is reported with its line.

Row handling
------------
A data row whose cell count differs from the header is *ragged* and is
reported.  Missing trailing cells of a short row count as null; extra cells
of a long row are ignored for profiling.

Only the Python standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "SNIFF_DELIMITERS",
    "TYPE_PRIORITY",
    "profile_csv",
]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

# Delimiters considered when sniffing the dialect; ``,`` is the fallback.
SNIFF_DELIMITERS = ",;\t|"

# Tie-break order for column types with equally many cells (first wins).
TYPE_PRIORITY = ("string", "float", "int", "bool", "iso_date")

_SNIFF_SAMPLE_CHARS = 65536
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    """Return the raw type of a non-null, stripped cell value."""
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


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(line, cells)`` for every non-blank row, with its 1-based start line."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            cells = next(reader)
        except StopIteration:
            break
        if cells:
            rows.append((start, cells))
    return rows


def _pick_type(counts: Counter[str]) -> str:
    best = max(counts.values())
    for name in TYPE_PRIORITY:
        if counts.get(name, 0) == best:
            return name
    raise AssertionError("unreachable: counts are never empty")  # pragma: no cover


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict, list[dict]]:
    """Profile one column; ``cells`` holds ``(line, stripped_value)`` per data row."""
    non_null = [(line, value) for line, value in cells if value != ""]
    raw = [(line, value, _classify(value)) for line, value in non_null]

    counts = Counter(kind for _, _, kind in raw)
    has_float = counts["float"] > 0
    effective = [
        (line, value, "float" if has_float and kind == "int" else kind)
        for line, value, kind in raw
    ]
    column_type = _pick_type(Counter(kind for _, _, kind in effective)) if effective else "string"

    drift: list[dict] = []
    conforming: list[str] = []
    for line, value, kind in effective:
        if kind != column_type:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "value": value,
                    "expected_type": column_type,
                    "observed_type": kind,
                }
            )
        else:
            conforming.append(value)

    minimum: int | float | str | None = None
    maximum: int | float | str | None = None
    if conforming and column_type in ("int", "float"):
        numbers = [float(v) for v in conforming] if column_type == "float" else [int(v) for v in conforming]
        minimum, maximum = min(numbers), max(numbers)
    elif conforming and column_type in ("iso_date", "string"):
        minimum, maximum = min(conforming), max(conforming)

    null_count = row_count - len(non_null)
    null_rate = round(null_count / row_count, 4) if row_count else 0.0
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in non_null}),
        "min": minimum,
        "max": maximum,
        "high_null": null_rate > high_null_threshold,
    }
    return column, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` is sniffed from :data:`SNIFF_DELIMITERS` when omitted.  A
    column is ``high_null`` (and listed in ``issues.high_null_columns``) when
    its null rate is strictly greater than ``high_null_threshold``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    if len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    rows = _read_rows(text, delimiter)
    if not rows:
        header_line, header = None, []
        data_rows: list[tuple[int, list[str]]] = []
    else:
        header_line, raw_header = rows[0]
        header = [name.strip() for name in raw_header]
        data_rows = rows[1:]

    width = len(header)
    row_count = len(data_rows)

    ragged = [
        {"line": line, "expected": width, "actual": len(cells)}
        for line, cells in data_rows
        if len(cells) != width
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "indices": indices}
        for name, indices in positions.items()
        if len(indices) > 1
    ]

    columns: list[dict] = []
    drift: list[dict] = []
    for index, name in enumerate(header):
        cells = [
            (line, cells_row[index].strip() if index < len(cells_row) else "")
            for line, cells_row in data_rows
        ]
        column, column_drift = _profile_column(
            index, name, cells, row_count, high_null_threshold
        )
        columns.append(column)
        drift.extend(column_drift)

    drift.sort(key=lambda item: (item["line"], item["index"]))
    issues = {
        "ragged_rows": ragged,
        "duplicate_headers": duplicate_headers,
        "high_null_columns": [col["name"] for col in columns if col["high_null"]],
        "type_drift": drift,
    }
    return {
        "dialect": {"delimiter": delimiter},
        "header_line": header_line,
        "row_count": row_count,
        "column_count": width,
        "high_null_threshold": high_null_threshold,
        "columns": columns,
        "issues": issues,
    }
