"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

The input is CSV text, parsed with the stdlib :mod:`csv` module only.

``profile_csv`` returns a JSON-serializable report:

* ``delimiter`` / ``quotechar`` - the dialect chosen by ``detect_dialect``.
* ``header_line`` - 1-based line of the header record (``None`` if no header).
* ``row_count`` - number of non-blank data records after the header.
* ``columns`` - one entry per header column, in header order, with the inferred
  ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null
  statistics, distinct count, ``min``/``max`` bounds and the exact 1-based lines
  of the column's empty cells (short rows contribute their missing cells).
* ``findings`` - ``ragged_rows``, ``duplicate_headers``, ``high_null_columns``
  and ``type_drift_rows``, each carrying exact 1-based line numbers.

Column type rule: a cell is null when it is empty after stripping whitespace.
The column type is the most common type among its non-null cells; an ``int``
cell counts as ``float`` once the column holds a ``float``.  Ties are broken by
the order ``float, int, bool, iso_date, string`` (more specific first).  Every
non-null cell whose type does not conform to that type is type drift.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import re
from collections import Counter
from typing import Any

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
DEFAULT_DELIMITER = ","
QUOTECHAR = '"'
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
TYPE_ORDER = ("float", "int", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str:
    """Return the type name of one stripped, non-empty cell value."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for each non-blank CSV record."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=QUOTECHAR
    )
    out: list[tuple[int, list[str]]] = []
    previous = 0
    for fields in reader:
        start = previous + 1
        previous = reader.line_num
        if fields:  # csv yields [] for blank lines; they are not records
            out.append((start, fields))
    return out


def detect_dialect(text: str) -> str:
    """Pick the delimiter whose field counts are most consistent.

    Each candidate is scored by ``(records agreeing with the modal field count,
    modal field count)``; a candidate yielding fewer than two fields is ignored.
    Ties go to the earlier candidate, and the default is ``,``.
    """
    best: tuple[int, int] | None = None
    chosen = DEFAULT_DELIMITER
    for candidate in DELIMITER_CANDIDATES:
        counts = [len(fields) for _, fields in _records(text, candidate)]
        if not counts or max(counts) < 2:
            continue
        freq = Counter(counts)
        modal = max(freq, key=lambda c: (freq[c], c))
        score = (freq[modal], modal)
        if best is None or score > best:
            best = score
            chosen = candidate
    return chosen


def _conforms(cell_type: str, dominant: str) -> bool:
    return cell_type == dominant or (dominant == "float" and cell_type == "int")


def _convert(value: str, dominant: str) -> Any:
    if dominant == "float":
        return float(value)
    if dominant == "int":
        return int(value)
    if dominant == "bool":
        return value.lower() == "true"
    return value  # iso_date (ISO strings sort chronologically) and string


def _profile_column(
    index: int,
    name: str,
    header_line: int,
    cells: list[tuple[int, str]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Profile one column.

    ``cells`` holds ``(line, stripped_value)`` for every data row; missing
    cells of short rows are passed as ``""``.  Returns the column report, its
    type-drift entries and a high-null entry (or ``None``).
    """
    empty_lines = [line for line, value in cells if value == ""]
    non_null = [(line, value, classify_value(value)) for line, value in cells if value != ""]

    counts = Counter(cell_type for _, _, cell_type in non_null)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    if counts:
        dominant = max(
            (t for t in TYPE_ORDER if counts[t]),
            key=lambda t: (counts[t], -TYPE_ORDER.index(t)),
        )
    else:
        dominant = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[Any] = []
    for line, value, cell_type in non_null:
        if _conforms(cell_type, dominant):
            conforming.append(_convert(value, dominant))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "value": value,
                    "expected_type": dominant,
                    "actual_type": cell_type,
                }
            )

    null_count = len(empty_lines)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    column = {
        "index": index,
        "name": name,
        "type": dominant,
        "header_line": header_line,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
        "empty_cell_lines": empty_lines,
    }
    high_null = None
    if null_count and null_rate >= high_null_threshold:
        high_null = {
            "name": name,
            "index": index,
            "header_line": header_line,
            "null_rate": null_rate,
            "empty_cell_lines": empty_lines,
        }
    return column, drift, high_null


def profile_csv(text: str, *, high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be within [0, 1]")

    delimiter = detect_dialect(text)
    records = _records(text, delimiter)
    findings: dict[str, list[Any]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift_rows": [],
    }
    report: dict[str, Any] = {
        "delimiter": delimiter,
        "quotechar": QUOTECHAR,
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "findings": findings,
    }
    if not records:
        return report

    header_line, header = records[0]
    names = [h.strip() for h in header]
    data = records[1:]
    width = len(names)
    report["header_line"] = header_line
    report["row_count"] = len(data)

    for line, fields in data:
        if len(fields) != width:
            findings["ragged_rows"].append(
                {"line": line, "expected_fields": width, "actual_fields": len(fields)}
            )

    for index, name in enumerate(names):
        cells = [
            (line, fields[index].strip() if index < len(fields) else "")
            for line, fields in data
        ]
        column, drift, high_null = _profile_column(
            index, name, header_line, cells, len(data), high_null_threshold
        )
        report["columns"].append(column)
        findings["type_drift_rows"].extend(drift)
        if high_null is not None:
            findings["high_null_columns"].append(high_null)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            findings["duplicate_headers"].append(
                {"name": name, "header_line": header_line, "indices": indices}
            )

    findings["type_drift_rows"].sort(key=lambda d: (d["line"], d["index"]))
    return report


def to_json(report: dict[str, Any]) -> str:
    """Serialize a report deterministically (sorted keys, no NaN/Infinity)."""
    return json.dumps(report, sort_keys=True, allow_nan=False)
