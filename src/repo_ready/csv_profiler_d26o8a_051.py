"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; blank lines are
skipped but still counted, so every reported line number is the exact 1-based
physical line on which a record starts.

Each cell is stripped and classified as one of ``int``, ``float``, ``bool``
(``true``/``false``, case-insensitive), ``iso_date`` (``YYYY-MM-DD``) or
``string``.  Empty cells and the tokens in :data:`NULL_TOKENS` are nulls; cells
missing from short rows are nulls too, while extra cells of long rows are
ignored.

A column's type is chosen from its non-null values: when both ints and floats
occur the ints are counted as floats, and the most frequent kind wins if it
covers a strict majority of the values; otherwise the column is ``string``.
Values not compatible with the column type (ints are compatible with
``float``) are reported as type drift and excluded from ``min``/``max``.
Bounds are numeric for ``int``/``float``, chronological for ``iso_date``,
``False``/``True`` for ``bool`` and lexicographic for ``string``.

Anomalies reported:

* ``ragged_rows``: records whose field count differs from the header's.
* ``duplicate_headers``: header names used by more than one column.
* ``high_null_columns``: columns whose null rate is at least
  ``null_threshold`` (only when there is at least one data row).
* ``type_drift``: cells whose kind does not match their column's type.

The report is JSON-serializable, columns appear in header order and every
list is sorted, so identical input always yields an identical report.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

_CANDIDATE_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a stripped cell value, or ``None`` if it is null."""
    if value.lower() in NULL_TOKENS:
        return None
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _detect_dialect(text: str) -> tuple[str, str]:
    """Return ``(delimiter, quotechar)``, falling back to ``(",", '"')``."""
    sample = "\n".join(text.splitlines()[:20])
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return sniffed.delimiter, sniffed.quotechar or '"'


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields and any(field.strip() for field in fields):
            records.append((start_line, fields))
    return records


def _column_type(kinds: Counter[str]) -> str:
    if not kinds:
        return "string"
    folded = Counter(kinds)
    if folded["int"] and folded["float"]:
        folded["float"] += folded.pop("int")
    kind, count = max(folded.items(), key=lambda item: (item[1], -TYPES.index(item[0])))
    return kind if count * 2 > sum(folded.values()) else "string"


def _compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _bound_key(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  ``null_threshold`` is the null
    rate (0..1) at or above which a column is flagged as high-null.
    """
    if delimiter is None:
        delimiter, quotechar = _detect_dialect(text)
    else:
        quotechar = '"'
    records = _read_records(text, delimiter, quotechar)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["row_count"] = len(rows)
    report["column_count"] = len(header)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "found": len(fields)}
            )

    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header, start=1):
        cells = [
            (line, fields[index - 1].strip() if index <= len(fields) else "")
            for line, fields in rows
        ]
        classified = [(line, value, classify_value(value)) for line, value in cells]
        null_lines = [line for line, _, kind in classified if kind is None]
        present = [(line, value, kind) for line, value, kind in classified if kind is not None]
        column_type = _column_type(Counter(kind for _, _, kind in present))

        bounded = []
        for line, value, kind in present:
            if _compatible(kind, column_type):
                bounded.append(_bound_key(value, column_type))
            else:
                drift.append(
                    {
                        "line": line,
                        "column": index,
                        "name": name,
                        "value": value,
                        "expected": column_type,
                        "found": kind,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(bounded) if bounded else None,
                "max": max(bounded) if bounded else None,
                "type_counts": dict(sorted(Counter(kind for _, _, kind in present).items())),
            }
        )
        if rows and null_rate >= null_threshold:
            anomalies["high_null_columns"].append(
                {"column": index, "name": name, "null_rate": null_rate, "null_lines": null_lines}
            )

    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["column"]))
    return report
