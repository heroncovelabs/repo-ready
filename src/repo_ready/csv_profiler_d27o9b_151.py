"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank row is the header; every later non-blank row is a
data row.  Blank (or whitespace-only) lines are skipped but still count
towards line numbers, and a quoted field spanning several physical lines is
reported at the line where its row starts.  All line numbers are 1-based physical lines of the input.

Dialect
-------
When no ``delimiter`` is given, it is chosen from ``, ; TAB |`` as the
candidate occurring most often in the header line (ties go to the earlier
candidate; ``,`` when none occurs).

Values and types
----------------
Cells are stripped of surrounding whitespace.  A cell is *null* when it is
empty or one of ``NA``, ``N/A``, ``null`` or ``None`` (case-insensitive);
cells missing from short rows are null too.  Every other cell is classified
as the first matching kind of:

``int``       optional sign followed by digits, e.g. ``-42``
``float``     decimal or exponent notation, e.g. ``3.5``, ``1e-3``
``bool``      ``true`` or ``false`` (case-insensitive)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

A column's type is its most common kind, where ``int`` cells count as
``float`` once the column holds any ``float`` cell.  Ties go to the earlier
kind in the list above, and a column without non-null cells is ``string``.
A ``float`` column accepts ``int`` cells and a ``string`` column accepts any
cell; every other non-null cell whose kind differs from the column type is a
*type drift*.

Bounds (``min``/``max``) are computed over the cells that fit the column
type: numerically for ``int``/``float``, as booleans for ``bool`` and
lexicographically for ``iso_date`` and ``string``.

Anomalies
---------
``duplicate_header``  a header name used by more than one column
``ragged_row``        a data row whose field count differs from the header
``type_drift``        a cell whose kind does not fit its column type
``high_null``         a column whose null rate is at least ``null_threshold``

Anomalies are listed in that grouping: duplicate headers in first-use order,
then row anomalies by line (ragged before drift, drift by column), then
high-null columns in column order.  The report holds only dicts, lists,
strings, numbers, booleans and ``None``, so it is JSON-serializable, and it is
fully deterministic for a given input.
"""

import csv
import io
import re
from datetime import date

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a cell, or ``None`` if it is null."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first_line.count(candidate) for candidate in DELIMITER_CANDIDATES]
    best = max(counts, default=0)
    return DELIMITER_CANDIDATES[counts.index(best)] if best else ","


def _infer_type(kind_counts: dict[str, int]) -> str:
    counts = dict(kind_counts)
    if counts["float"]:
        counts["float"] += counts["int"]
        counts["int"] = 0
    best = max(counts.values())
    if best == 0:
        return "string"
    return next(kind for kind in TYPES if counts[kind] == best)


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _typed(text: str, column_type: str) -> object:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank rows paired with the 1-based line they start on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if len(row) > 1 or "".join(row).strip():
            rows.append((start_line, row))
    return rows


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect`` (``delimiter`` and ``header_line``),
    ``row_count``, ``column_count``, ``columns`` (one entry per header column,
    in column order) and ``anomalies``.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    rows = _read_rows(text, delimiter)
    if not rows:
        return {
            "dialect": {"delimiter": delimiter, "header_line": None},
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header_row = rows[0]
    data_rows = rows[1:]
    names = [cell.strip() for cell in header_row]
    width = len(names)

    header_anomalies = []
    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        positions_by_name.setdefault(name, []).append(position)
    for name, positions in positions_by_name.items():
        if len(positions) > 1:
            header_anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "positions": positions,
                    "message": f"header {name!r} appears in columns {positions}",
                }
            )

    # First pass: classify every cell so column types can be inferred.
    kinds = [[classify_value(row[i]) if i < len(row) else None for i in range(width)] for _, row in data_rows]
    kind_counts = [dict.fromkeys(TYPES, 0) for _ in range(width)]
    for row_kinds in kinds:
        for i, kind in enumerate(row_kinds):
            if kind is not None:
                kind_counts[i][kind] += 1
    column_types = [_infer_type(counts) for counts in kind_counts]

    # Second pass: gather statistics and row anomalies against those types.
    null_lines: list[list[int]] = [[] for _ in range(width)]
    distinct: list[set[str]] = [set() for _ in range(width)]
    bounds: list[list[object]] = [[] for _ in range(width)]
    row_anomalies = []
    for (line, row), row_kinds in zip(data_rows, kinds):
        if len(row) != width:
            row_anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(row),
                    "message": f"line {line} has {len(row)} fields, expected {width}",
                }
            )
        for i, kind in enumerate(row_kinds):
            if kind is None:
                null_lines[i].append(line)
                continue
            value = row[i].strip()
            distinct[i].add(value)
            if _fits(kind, column_types[i]):
                bounds[i].append(_typed(value, column_types[i]))
            else:
                row_anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": names[i],
                        "position": i + 1,
                        "expected": column_types[i],
                        "actual": kind,
                        "value": value,
                        "message": (
                            f"line {line} column {names[i]!r}: {kind} value {value!r} "
                            f"in {column_types[i]} column"
                        ),
                    }
                )

    row_count = len(data_rows)
    columns = []
    null_anomalies = []
    for i, name in enumerate(names):
        null_count = len(null_lines[i])
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        columns.append(
            {
                "position": i + 1,
                "name": name,
                "type": column_types[i],
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(distinct[i]),
                "min": min(bounds[i]) if bounds[i] else None,
                "max": max(bounds[i]) if bounds[i] else None,
                "type_counts": kind_counts[i],
            }
        )
        if row_count and null_rate >= null_threshold:
            null_anomalies.append(
                {
                    "kind": "high_null",
                    "column": name,
                    "position": i + 1,
                    "null_rate": null_rate,
                    "lines": null_lines[i],
                    "message": f"column {name!r} is {null_rate:.1%} null",
                }
            )

    return {
        "dialect": {"delimiter": delimiter, "header_line": header_line},
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": header_anomalies + row_anomalies + null_anomalies,
    }
