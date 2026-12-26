"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`re`, :mod:`datetime`).
:func:`profile_csv` takes CSV text and returns a JSON-serializable dict:

- ``dialect``: the delimiter used (given, or chosen by :func:`detect_delimiter`);
- ``header``: the stripped header names, in column order;
- ``row_count``: non-blank data records after the header;
- ``columns``: one entry per header column, in column order, with ``type``
  (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), ``null_count``,
  ``null_rate``, ``distinct_count``, and ``min``/``max`` bounds;
- ``anomalies``: ``ragged_rows``, ``duplicate_headers``,
  ``high_null_columns`` and ``type_drift``, each with exact 1-based line
  numbers of the physical source line where the record starts.

Cell rules:

- A cell is null when it is empty after stripping whitespace.
- Non-null cells are classified as ``bool`` (true/false, any case), ``int``,
  ``float`` (finite decimals only; ``nan``/``inf`` stay strings), ``iso_date``
  (``YYYY-MM-DD`` that is a real date) or ``string``.
- A column's type is its most common cell type, where ``int`` cells count as
  ``float`` once the column holds any float. Ties go to ``string``, then to the
  fixed order ``int``, ``float``, ``bool``, ``iso_date``.
- Every other non-null cell is type drift and is reported with its line.
- ``min``/``max`` cover only the conforming cells; they are numbers for
  ``int``/``float``, ISO strings for ``iso_date``, text for ``string`` and
  ``None`` for ``bool``.

Ragged rows keep their own cells. A missing trailing cell counts as null and
extra cells are ignored.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date
from typing import Any

__all__ = [
    "COLUMN_TYPES",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "detect_delimiter",
    "profile_csv",
]

#: Column types from the most general to the most specific.
COLUMN_TYPES = ("string", "int", "float", "bool", "iso_date")

#: Null rate at or above which a column is reported as high-null.
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_SNIFF_RECORDS = 50

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _records(text: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(start_line, cells)`` for every record, blank ones included."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=False)
    while True:
        start = reader.line_num + 1
        try:
            cells = next(reader)
        except StopIteration:
            return
        yield start, cells


def detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that gives the most consistent field counts.

    Only the first few non-blank records are examined.  A candidate scores by
    how many of those records share the modal field count, provided that count
    is greater than one.  Ties go to the earlier candidate in ``,;\\t|`` order,
    and ``","`` is returned when nothing splits the text.
    """
    text = text.lstrip("\ufeff")
    best, best_score = ",", (0, 0)
    for candidate in _DELIMITER_CANDIDATES:
        counts: list[int] = []
        for _, cells in _records(text, candidate):
            if not _is_blank(cells):
                counts.append(len(cells))
                if len(counts) >= _SNIFF_RECORDS:
                    break
        if not counts:
            continue
        modal, modal_hits = max(
            Counter(counts).items(), key=lambda item: (item[1], item[0])
        )
        if modal <= 1:
            continue
        score = (modal_hits, modal)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _is_blank(cells: list[str]) -> bool:
    """A record with no cells, or one whitespace-only cell, is a blank line."""
    return not cells or (len(cells) == 1 and not cells[0].strip())


def _classify(value: str) -> str:
    """Return the type of one stripped, non-null cell."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _as_bound(value: str, kind: str) -> Any:
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    return value


def _dominant_type(types: list[str]) -> str:
    """Most common type; ``int`` counts as ``float`` when a float is present."""
    counts = Counter(types)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    order = {name: index for index, name in enumerate(COLUMN_TYPES)}
    # Highest count first; then prefer "string"; then the fixed type order.
    return max(
        counts,
        key=lambda name: (counts[name], name == "string", -order[name]),
    )


def _rounded(value: float) -> float:
    return round(value, 6)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  Empty or whitespace-only input
    gives an empty report with no columns and no anomalies.  Raises
    ``ValueError`` when ``high_null_threshold`` is outside ``[0, 1]``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.lstrip("\ufeff")
    if delimiter is None:
        delimiter = detect_delimiter(text)

    header: list[str] | None = None
    header_line = 0
    # Each data record: (line, cells padded to the header width).
    rows: list[tuple[int, list[str | None]]] = []
    ragged: list[dict[str, Any]] = []

    for start, cells in _records(text, delimiter):
        if _is_blank(cells):
            continue
        if header is None:
            header = [cell.strip() for cell in cells]
            header_line = start
            continue
        width = len(header)
        if len(cells) != width:
            ragged.append({"line": start, "expected": width, "actual": len(cells)})
        padded: list[str | None] = [
            cells[i].strip() if i < len(cells) else None for i in range(width)
        ]
        rows.append((start, padded))

    if header is None:
        header = []

    anomalies: dict[str, list[dict[str, Any]]] = {
        "ragged_rows": ragged,
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "columns": indices, "line": header_line}
            )

    row_count = len(rows)
    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, row[index]) for line, row in rows]
        values = [(line, value) for line, value in cells if value not in (None, "")]
        null_count = row_count - len(values)
        null_rate = null_count / row_count if row_count else 0.0

        types = [(line, value, _classify(value)) for line, value in values]
        column_type = _dominant_type([kind for _, _, kind in types])
        if column_type == "float":
            # Ints are floats once the column holds a float.
            conforming = {"int", "float"}
        else:
            conforming = {column_type}

        bounds: list[Any] = []
        for line, value, kind in types:
            if kind not in conforming:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "column_index": index,
                        "expected_type": column_type,
                        "actual_type": kind,
                        "value": value,
                    }
                )
            elif column_type != "bool":
                bounds.append(_as_bound(value, "float" if column_type == "float" else kind))

        min_value = max_value = None
        if bounds:
            min_value, max_value = min(bounds), max(bounds)

        distinct_count = len({value for _, value in values})
        if row_count and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"name": name, "column_index": index, "null_rate": _rounded(null_rate)}
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "cell_count": row_count,
                "null_count": null_count,
                "null_rate": _rounded(null_rate),
                "distinct_count": distinct_count,
                "min": min_value,
                "max": max_value,
            }
        )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["column_index"]))

    return {
        "dialect": {"delimiter": delimiter},
        "header": header,
        "row_count": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }
