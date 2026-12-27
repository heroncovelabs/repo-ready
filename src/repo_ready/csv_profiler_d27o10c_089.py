"""Profile CSV text: per-column types, null rates, bounds, and data-quality anomalies.

Only the Python standard library is used.  The same input always yields the
same report, and every report is JSON-serializable.

Cell types, checked in this order on the whitespace-stripped value:

* ``bool``: ``true`` or ``false`` (case-insensitive).
* ``int``: an optionally signed run of digits.
* ``float``: a decimal number with a fraction and/or exponent.
* ``iso_date``: a valid calendar date written ``YYYY-MM-DD``.
* ``string``: anything else.

A null cell is one whose stripped value is empty.  The column type is the most
common type among its non-null cells; an ``int`` cell counts as ``float`` when
the column holds at least one ``float``.  Ties go to the type that appears first
in the column.  Every other non-null cell is type drift and is reported with
its 1-based line number, however few rows the column has.

Line numbers are the physical line on which each record starts.  Blank lines
are skipped.  Ragged rows (wrong field count) are reported and excluded from the
column statistics.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from collections import Counter

__all__ = ["profile_csv", "classify_cell", "DEFAULT_HIGH_NULL_THRESHOLD", "CELL_TYPES"]

CELL_TYPES = ("bool", "int", "float", "iso_date", "string")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")


def classify_cell(value: str) -> str:
    """Return the type name of one non-null cell value (surrounding whitespace ignored)."""
    v = value.strip()
    low = v.lower()
    if low in ("true", "false"):
        return "bool"
    if _INT_RE.match(v):
        return "int"
    if _FLOAT_RE.match(v):
        return "float"
    if _DATE_RE.match(v):
        try:
            datetime.date.fromisoformat(v)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _to_typed(value: str, cell_type: str):
    """Convert a stripped value of ``cell_type`` to a JSON-friendly Python value."""
    v = value.strip()
    if cell_type == "bool":
        return v.lower() == "true"
    if cell_type == "int":
        return int(v)
    if cell_type == "float":
        return float(v)
    return v  # iso_date and string stay as text (ISO dates sort lexically)


def _read_records(text: str, delimiter: str):
    """Yield ``(start_line, row)`` for every non-blank record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    prev_end = 0
    while True:
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError(f"line {prev_end + 1}: {exc}") from exc
        start = prev_end + 1
        prev_end = reader.line_num
        if row == []:
            continue
        yield start, row


def _profile_column(name: str, index: int, cells: list[tuple[int, str]], row_count: int,
                    high_null_threshold: float) -> tuple[dict, list[dict]]:
    """Profile one column.

    ``cells`` holds ``(line, raw_value)`` for every well-formed row, in file order.
    Returns the column report and its list of drift entries.
    """
    non_null = [(line, v.strip()) for line, v in cells if v.strip() != ""]
    null_count = len(cells) - len(non_null)

    raw_types = [(line, v, classify_cell(v)) for line, v in non_null]
    has_float = any(t == "float" for _, _, t in raw_types)

    def effective(t: str) -> str:
        return "float" if (has_float and t == "int") else t

    eff = [(line, v, effective(t)) for line, v, t in raw_types]
    counts = Counter(t for _, _, t in eff)
    first_seen: dict[str, int] = {}
    for pos, (_, _, t) in enumerate(eff):
        first_seen.setdefault(t, pos)
    if counts:
        winner = min(counts, key=lambda t: (-counts[t], first_seen[t]))
    else:
        winner = "string"

    drift = []
    conforming = []
    for line, v, t in eff:
        if t != winner:
            drift.append({"line": line, "column": name, "value": v, "expected_type": winner})
        else:
            conforming.append(v)

    if conforming:
        typed = [_to_typed(v, winner) for v in conforming]
        lo, hi = min(typed), max(typed)
    else:
        lo = hi = None

    null_rate = (null_count / len(cells)) if cells else 0.0
    report = {
        "name": name,
        "index": index,
        "type": winner,
        "row_count": len(cells),
        "null_count": null_count,
        "null_rate": round(null_rate, 6),
        "high_null": null_rate >= high_null_threshold and len(cells) > 0,
        "distinct_count": len({v for _, v in non_null}),
        "min": lo,
        "max": hi,
        "drift_count": len(drift),
    }
    return report, drift


def profile_csv(text: str, *, delimiter: str = ",",
                high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD) -> dict:
    """Profile CSV ``text`` whose first non-blank record is the header.

    Returns a dict with keys:

    * ``delimiter``: the field delimiter used.
    * ``header``: stripped header names in column order.
    * ``row_count``: number of data records (blank lines excluded).
    * ``well_formed_row_count``: data records whose width matches the header.
    * ``ragged_rows``: ``{"line", "expected", "actual"}`` per wrong-width record.
    * ``duplicate_headers``: ``{"name", "indices"}`` (0-based) per repeated name,
      ordered by first occurrence.
    * ``columns``: one report per header column, in column order.
    * ``high_null_columns``: names whose null rate is at least ``high_null_threshold``.
    * ``type_drift``: ``{"line", "column", "value", "expected_type"}`` per drifting cell,
      in file order then column order.
    """
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    records = list(_read_records(text, delimiter))
    if not records:
        return {
            "delimiter": delimiter,
            "header": [],
            "row_count": 0,
            "well_formed_row_count": 0,
            "ragged_rows": [],
            "duplicate_headers": [],
            "columns": [],
            "high_null_columns": [],
            "type_drift": [],
        }

    _, raw_header = records[0]
    header = [h.strip() for h in raw_header]
    width = len(header)
    data = records[1:]

    ragged = []
    good = []
    for line, row in data:
        if len(row) != width:
            ragged.append({"line": line, "expected": width, "actual": len(row)})
        else:
            good.append((line, row))

    positions: dict[str, list[int]] = {}
    for i, h in enumerate(header):
        positions.setdefault(h, []).append(i)
    duplicates = [{"name": n, "indices": idx} for n, idx in positions.items() if len(idx) > 1]

    columns = []
    drift_all: list[tuple[int, int, dict]] = []
    for i, name in enumerate(header):
        cells = [(line, row[i]) for line, row in good]
        report, drift = _profile_column(name, i, cells, len(good), high_null_threshold)
        columns.append(report)
        for d in drift:
            drift_all.append((d["line"], i, d))

    drift_all.sort(key=lambda t: (t[0], t[1]))

    return {
        "delimiter": delimiter,
        "header": header,
        "row_count": len(data),
        "well_formed_row_count": len(good),
        "ragged_rows": ragged,
        "duplicate_headers": duplicates,
        "columns": columns,
        "high_null_columns": [c["name"] for c in columns if c["high_null"]],
        "type_drift": [d for _, _, d in drift_all],
    }
