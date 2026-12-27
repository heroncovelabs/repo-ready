"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

:func:`profile_csv` takes CSV *text* and returns a JSON-serializable report:

* ``dialect``: delimiter and quote character (sniffed, falling back to
  ``","`` / ``'"'`` when sniffing is inconclusive).
* ``columns``: one entry per header column, in header order, with the inferred
  type, null count/rate, distinct count and min/max bounds.
* ``ragged_rows``: data records whose field count differs from the header.
* ``duplicate_headers``: header names that occur more than once.
* ``high_null_columns``: columns whose null rate exceeds a threshold.
* ``type_drift``: non-null cells that do not match their column's dominant
  type, each with its exact 1-based line number.

Type inference per cell (after stripping surrounding whitespace):

* ``bool``: ``true`` / ``false`` (case-insensitive);
* ``int``: optional sign followed by digits;
* ``float``: a plain decimal number (``1.5``, ``-.5``, ``1e3``);
* ``iso_date``: ``YYYY-MM-DD`` forming a valid calendar date;
* ``string``: anything else.

Empty (or whitespace-only) cells are nulls and are not typed.  The dominant
type of a column is its most common type among non-null cells; ties resolve in
the order bool, int, float, iso_date, string.  Once a column holds at least one
float, its int cells count as float.  Every other non-null cell is drift.

Statistics use only well-formed rows (those whose field count equals the header
count); ragged rows are reported and excluded.  Min/max bounds are computed over
the cells that conform to the dominant type (``None`` for bool or empty
columns).  Blank lines (empty or whitespace-only) are skipped.  Only the Python standard library is used
and results are deterministic.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from collections import Counter
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "TYPE_ORDER", "infer_cell_type", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

# Tie-break order for the dominant type; ``int`` is merged into ``float``.
TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_BYTES = 8192


def infer_cell_type(value: str) -> str | None:
    """Return the type name of one cell, or ``None`` for a null cell."""
    v = value.strip()
    if not v:
        return None
    if v.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(v):
        return "int"
    if _FLOAT_RE.fullmatch(v):
        return "float"
    if _DATE_RE.fullmatch(v):
        try:
            datetime.date.fromisoformat(v)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_dialect(text: str) -> dict[str, str]:
    default = {"delimiter": ",", "quotechar": '"'}
    sample = text[:_SNIFF_BYTES]
    if not sample.strip():
        return default
    try:
        found = csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return default
    return {"delimiter": found.delimiter, "quotechar": found.quotechar or '"'}


def _read_records(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record (1-based lines).

    A record is blank when it is empty or is a single whitespace-only field.
    """
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {start}: {exc}") from exc
        if row and not (len(row) == 1 and not row[0].strip()):
            records.append((start, row))
    return records


def _dominant_type(counts: Counter[str]) -> str | None:
    if not counts:
        return None
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    best = max(counts.values())
    for name in TYPE_ORDER:
        if counts.get(name) == best:
            return name
    return None  # pragma: no cover - counts only contain TYPE_ORDER names


def _conforms(cell_type: str, dominant: str) -> bool:
    return cell_type == dominant or (dominant == "float" and cell_type == "int")


def _bounds(values: list[str], dominant: str) -> tuple[Any, Any]:
    if not values or dominant == "bool":
        return None, None
    if dominant == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if dominant == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    return min(values), max(values)  # iso_date (ISO order is chronological) or string


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  Empty input yields an empty
    report with no columns.  Raises ``ValueError`` on malformed CSV syntax.
    """
    dialect = _sniff_dialect(text)
    records = _read_records(text, dialect)
    report: dict[str, Any] = {
        "dialect": dialect,
        "row_count": 0,
        "well_formed_row_count": 0,
        "columns": [],
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    if not records:
        return report

    _, header = records[0]
    width = len(header)
    names = [h.strip() for h in header]

    by_name: dict[str, list[int]] = {}
    for idx, name in enumerate(names):
        by_name.setdefault(name, []).append(idx)
    report["duplicate_headers"] = [
        {"name": name, "indices": idxs}
        for name, idxs in sorted(by_name.items(), key=lambda item: item[1][0])
        if len(idxs) > 1
    ]

    data = records[1:]
    report["row_count"] = len(data)
    good: list[tuple[int, list[str]]] = []
    for line, fields in data:
        if len(fields) == width:
            good.append((line, fields))
        else:
            report["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(fields)}
            )
    report["well_formed_row_count"] = len(good)

    cell_types: list[list[str | None]] = []
    for idx in range(width):
        cell_types.append([infer_cell_type(fields[idx]) for _, fields in good])

    for idx in range(width):
        name = names[idx]
        types = cell_types[idx]
        present = [(line, fields[idx].strip(), t) for (line, fields), t in zip(good, types) if t]
        null_count = len(types) - len(present)
        null_rate = null_count / len(good) if good else 0.0

        counts: Counter[str] = Counter(t for _, _, t in present if t)
        dominant = _dominant_type(counts) or "string"
        conforming = [v for _, v, t in present if t and _conforms(t, dominant)]
        lo, hi = _bounds(conforming, dominant)

        for line, value, t in present:
            if t is not None and not _conforms(t, dominant):
                report["type_drift"].append(
                    {
                        "line": line,
                        "column_index": idx,
                        "column_name": name,
                        "value": value,
                        "expected_type": dominant,
                        "actual_type": t,
                    }
                )

        report["columns"].append(
            {
                "index": idx,
                "name": name,
                "type": dominant,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v for _, v, _ in present}),
                "min": lo,
                "max": hi,
            }
        )
        if good and null_rate > high_null_threshold:
            report["high_null_columns"].append(
                {"index": idx, "name": name, "null_rate": null_rate}
            )

    return report
