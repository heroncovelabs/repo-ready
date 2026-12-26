"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (``csv``, ``json``-compatible output only).  The input is
CSV *text*; nothing is read from disk or the network::

    report = profile_csv("id,price,when\\n1,2.5,2024-01-03\\n2,3,2024-01-04\\n")

Column types
------------
Each non-null cell is classified as ``bool`` (``true``/``false``, any case),
``int`` (optional sign and digits), ``float`` (finite decimal or exponent
notation), ``iso_date`` (``YYYY-MM-DD`` that is a real calendar date) or
``string`` (anything else).  A null cell is empty or whitespace-only.

The column type is the most common cell type among its non-null cells.  Once
the column holds a float, int cells count as float.  Ties are broken by the
order ``int, float, bool, iso_date, string`` so the result is deterministic.
A column whose cells are all null is typed ``string``.

Every other non-null cell is *type drift* and is reported with its 1-based
line number, including in short columns (``1, 2, x, 3``: ``x`` is drift).

Anomalies
---------
- ``ragged_rows``: data records whose field count differs from the header.
  They are reported and excluded from column statistics.
- ``duplicate_headers``: header names that occur more than once.
- ``high_null_columns``: columns whose null rate is strictly greater than the
  threshold (default 0.5).
- ``type_drift``: cells whose type differs from the column type.

Line numbers are 1-based physical line numbers of the record start, so a
quoted field spanning several lines is reported where it begins.  Blank lines
are skipped but still counted.
"""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import date
from typing import Any

__all__ = ["detect_delimiter", "profile_csv"]

TYPE_PRIORITY = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_CHARS = ",;\t|"
_SNIFF_SAMPLE = 65536


def detect_delimiter(text: str) -> str:
    """Return the delimiter for *text*, using ``csv.Sniffer`` over a fixed set.

    Falls back to ``","`` when the sniffer cannot decide.
    """
    sample = text[:_SNIFF_SAMPLE]
    if not sample.strip():
        return ","
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_CHARS).delimiter
    except csv.Error:
        return ","


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(type, normalised_value)`` for a stripped, non-null cell."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return "iso_date", value
    return "string", value


def _records(text: str, delimiter: str):
    """Yield ``(line_number, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            return
        if fields:
            yield start, fields


def _column_report(index: int, name: str, cells: list[tuple[int, str]],
                   considered: int, threshold: float) -> dict[str, Any]:
    """Build the statistics and drift list for one column.

    *cells* holds ``(line, stripped_value)`` for every considered row.
    """
    classified = []
    type_counts: dict[str, int] = {}
    for line, value in cells:
        if value == "":
            continue
        kind, normal = _classify(value)
        classified.append((line, value, kind, normal))
        type_counts[kind] = type_counts.get(kind, 0) + 1

    # Int counts as float once the column holds a float.
    if type_counts.get("float"):
        type_counts["float"] += type_counts.pop("int", 0)

    if type_counts:
        dominant = max(
            (kind for kind in TYPE_PRIORITY if kind in type_counts),
            key=lambda kind: (type_counts[kind], -TYPE_PRIORITY.index(kind)),
        )
    else:
        dominant = "string"

    def effective(kind: str) -> str:
        return "float" if dominant == "float" and kind == "int" else kind

    drift = []
    conforming = []
    for line, value, kind, normal in classified:
        if effective(kind) != dominant:
            drift.append({
                "line": line,
                "column": name,
                "value": value,
                "observed_type": kind,
                "expected_type": dominant,
            })
        else:
            conforming.append(normal)

    # Distinct values are compared after normalisation, keyed by type so that
    # e.g. bool True and int 1 stay apart.
    distinct = {(kind, normal) for _, _, kind, normal in classified}
    null_count = sum(1 for _, value in cells if value == "")
    null_rate = round(null_count / considered, 6) if considered else 0.0

    minimum = maximum = None
    if conforming and dominant != "bool":
        if dominant == "float":
            conforming = [float(v) for v in conforming]
        minimum, maximum = min(conforming), max(conforming)

    return {
        "index": index,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len(distinct),
        "min": minimum,
        "max": maximum,
        "drift_count": len(drift),
        "_drift": drift,
        "_high_null": null_rate > threshold,
    }


def profile_csv(text: str, *, delimiter: str | None = None,
                high_null_threshold: float = 0.5) -> dict[str, Any]:
    """Profile CSV *text* and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  ``delimiter`` overrides the
    sniffed dialect.  Columns and anomaly lists are ordered by column position
    and line number, so the same input always yields the same report.
    """
    if text.startswith("\ufeff"):
        text = text[1:]
    if delimiter is None:
        delimiter = detect_delimiter(text)

    records = _records(text, delimiter)
    header_line, header = next(records, (None, None))
    if header is None:
        return {
            "delimiter": delimiter,
            "header": [],
            "row_count": 0,
            "well_formed_row_count": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    names = [field.strip() for field in header]
    width = len(names)

    seen: dict[str, list[int]] = {}
    for position, name in enumerate(names):
        seen.setdefault(name, []).append(position)
    duplicates = [
        {"name": name, "line": header_line, "columns": pos}
        for name, pos in seen.items() if len(pos) > 1
    ]

    row_count = 0
    ragged = []
    good_rows: list[tuple[int, list[str]]] = []
    for line, fields in records:
        row_count += 1
        if len(fields) != width:
            ragged.append({"line": line, "expected": width, "actual": len(fields)})
        else:
            good_rows.append((line, [field.strip() for field in fields]))

    considered = len(good_rows)
    columns = []
    for position, name in enumerate(names):
        cells = [(line, row[position]) for line, row in good_rows]
        columns.append(_column_report(position, name, cells, considered,
                                      high_null_threshold))

    drift = sorted(
        (item for col in columns for item in col["_drift"]),
        key=lambda item: (item["line"], item["column"]),
    )
    high_null = [
        {"name": col["name"], "index": col["index"], "null_rate": col["null_rate"]}
        for col in columns if col["_high_null"]
    ]
    for col in columns:
        del col["_drift"]
        del col["_high_null"]

    return {
        "delimiter": delimiter,
        "header": names,
        "row_count": row_count,
        "well_formed_row_count": considered,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
