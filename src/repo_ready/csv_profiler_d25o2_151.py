"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are skipped but still count towards line numbers, and
all reported line numbers are 1-based physical lines of the input where the
record starts (a quoted field may span several lines).

Each cell is stripped and classified as one of :data:`TYPES` or as null when
its case-folded text is in :data:`NULL_TOKENS`.  Cells missing from short rows
count as null; extra cells in long rows are ignored for profiling.  A column's
type is the single type of its non-null cells, ``float`` when ints and floats
mix, and ``string`` otherwise (including all-null columns).

Anomalies reported:

* ``ragged_rows``: data rows whose cell count differs from the header width.
* ``duplicate_headers``: header names used by more than one column.
* ``high_null_columns``: columns whose null rate is at least the threshold.
* ``type_drift``: non-null cells whose type differs from the column's dominant
  (most common) type.  Ints are accepted in float columns, and columns whose
  dominant type is ``string`` never drift.

Only the Python standard library (:mod:`csv`) is used; the report is a plain
JSON-serializable dict with columns in header order and is deterministic.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")

NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "none", "null"})

SNIFF_DELIMITERS = ",;\t|"

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the type name of a single cell, or ``None`` when it is null."""
    text = value.strip()
    if text.casefold() in NULL_TOKENS:
        return None
    if text.casefold() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_dialect(text: str) -> dict:
    try:
        sniffed = csv.Sniffer().sniff(text[:4096], delimiters=SNIFF_DELIMITERS)
    except csv.Error:
        return {"delimiter": ",", "quotechar": '"'}
    return {"delimiter": sniffed.delimiter, "quotechar": sniffed.quotechar or '"'}


def _read_records(text: str, dialect: dict) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), **dialect)
    records = []
    end_line = 0
    for cells in reader:
        start_line = end_line + 1
        end_line = reader.line_num
        if cells:
            records.append((start_line, cells))
    return records


def _resolve_type(types: set[str]) -> str:
    if len(types) == 1:
        return next(iter(types))
    if types == {"int", "float"}:
        return "float"
    return "string"


def _dominant_type(counts: Counter) -> str | None:
    if not counts:
        return None
    # Ties are broken by the order of TYPES so the result is deterministic.
    return max(TYPES, key=lambda name: (counts[name], -TYPES.index(name)))


def _bound(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.casefold() == "true"
    return value


def _profile_column(
    index: int, name: str, rows: list[tuple[int, list[str]]]
) -> tuple[dict, list[dict]]:
    cells = []
    for line, row in rows:
        if index < len(row):
            text = row[index].strip()
            cells.append((line, text, classify_value(text)))
        else:
            cells.append((line, "", None))

    present = [(line, text, kind) for line, text, kind in cells if kind is not None]
    counts = Counter(kind for _, _, kind in present)
    column_type = _resolve_type(set(counts)) if counts else "string"
    bounds = [_bound(text, column_type) for _, text, _ in present]
    null_count = len(cells) - len(present)

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": {kind: counts[kind] for kind in TYPES if counts[kind]},
        "null_count": null_count,
        "null_rate": round(null_count / len(cells), 4) if cells else 0.0,
        "distinct_count": len({text for _, text, _ in present}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }

    expected = _dominant_type(counts)
    drift = []
    if expected not in (None, "string"):
        for line, text, kind in present:
            if kind == expected or (expected == "float" and kind == "int"):
                continue
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "expected": expected,
                    "actual": kind,
                    "value": text,
                }
            )
    return profile, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and report schema and data-quality anomalies.

    ``delimiter`` overrides dialect sniffing.  A column is reported in
    ``high_null_columns`` when its null rate is ``>= high_null_threshold``
    and there is at least one data row.

    Returns a dict with keys:

    * ``dialect``: ``{"delimiter", "quotechar"}`` used to parse the text.
    * ``header``: header names in order, and ``header_line`` (or ``None``).
    * ``row_count``: number of non-blank data rows.
    * ``columns``: one profile per header column, in column order, with
      ``index``, ``name``, ``type``, ``type_counts``, ``null_count``,
      ``null_rate``, ``distinct_count``, ``min`` and ``max``.
    * ``anomalies``: ``ragged_rows``, ``duplicate_headers``,
      ``high_null_columns`` and ``type_drift`` lists.
    * ``ok``: true only when no anomaly is reported.
    """
    dialect = _sniff_dialect(text)
    if delimiter is not None:
        dialect["delimiter"] = delimiter
    records = _read_records(text, dialect)

    anomalies: dict[str, list[dict]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    if not records:
        return {
            "dialect": dialect,
            "header": [],
            "header_line": None,
            "row_count": 0,
            "columns": [],
            "anomalies": anomalies,
            "ok": True,
        }

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "indices": indices, "line": header_line}
            )

    for line, row in rows:
        if len(row) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(row)}
            )

    columns = []
    for index, name in enumerate(header):
        profile, drift = _profile_column(index, name, rows)
        columns.append(profile)
        anomalies["type_drift"].extend(drift)
        if rows and profile["null_rate"] >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"name": name, "index": index, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))

    return {
        "dialect": dialect,
        "header": header,
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }
