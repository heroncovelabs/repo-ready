"""Deterministic CSV schema profiler and data-quality anomaly detector."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import date
from typing import Any

NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan", "nil"})
BOOL_TOKENS = frozenset({"true", "false"})
HIGH_NULL_THRESHOLD = 0.5
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_INT = re.compile(r"^[+-]?\d+$")
_FLOAT = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")


def classify_value(value: str) -> str | None:
    """Return the type of a single value, or None when it is null."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in BOOL_TOKENS:
        return "bool"
    if _INT.match(text):
        return "int"
    if _FLOAT.match(text):
        return "float"
    if _ISO_DATE.match(text):
        try:
            date.fromisoformat(text)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def _resolve_type(counts: dict[str, int]) -> str:
    kinds = set(counts)
    if not kinds:
        return "string"
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == {"int", "float"}:
        return "float"
    return "string"


def _dominant(counts: dict[str, int]) -> str:
    # Highest count wins; ties broken by name for determinism.
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def profile_csv(
    text: str,
    delimiter: str = ",",
    null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV text and return a JSON-serializable report."""
    anomalies: dict[str, list[dict[str, Any]]] = {
        "duplicate_headers": [],
        "ragged_rows": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report: dict[str, Any] = {
        "delimiter": delimiter,
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []
    for row in reader:
        line = reader.line_num
        if not row:
            continue  # blank line
        if header is None:
            header = row
            # line_num is the last line of the record; header is single-line
            # in practice, so report where the record ends.
            report["header_line"] = line
            continue
        rows.append((line, row))
    if header is None:
        return report

    width = len(header)
    report["column_count"] = width
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        positions.setdefault(name, []).append(idx)
    for name, idxs in sorted(positions.items(), key=lambda kv: kv[1][0]):
        if len(idxs) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "line": report["header_line"], "indexes": idxs}
            )

    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )

    for idx, name in enumerate(header):
        counts: dict[str, int] = {}
        kinds: list[tuple[int, str | None]] = []
        values: list[str] = []
        nulls = 0
        for line, row in rows:
            value = row[idx] if idx < len(row) else ""
            kind = classify_value(value)
            kinds.append((line, kind))
            if kind is None:
                nulls += 1
            else:
                counts[kind] = counts.get(kind, 0) + 1
                values.append(value.strip())
        col_type = _resolve_type(counts)
        total = len(rows)
        null_rate = round(nulls / total, 6) if total else 0.0
        minimum: Any = None
        maximum: Any = None
        if values:
            if col_type == "int":
                nums: list[Any] = [int(v) for v in values]
            elif col_type == "float":
                nums = [float(v) for v in values]
            elif col_type == "bool":
                nums = [v.lower() == "true" for v in values]
            else:
                nums = values
            minimum, maximum = min(nums), max(nums)
        report["columns"].append(
            {
                "index": idx,
                "name": name,
                "type": col_type,
                "type_counts": {k: counts[k] for k in sorted(counts)},
                "row_count": total,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": minimum,
                "max": maximum,
            }
        )
        if nulls and nulls / total >= null_threshold:
            anomalies["high_null_columns"].append(
                {"index": idx, "name": name, "null_rate": null_rate}
            )
        if len(counts) > 1 and set(counts) != {"int", "float"}:
            dominant = _dominant(counts)
            for line, kind in kinds:
                if kind is not None and kind != dominant:
                    anomalies["type_drift"].append(
                        {
                            "line": line,
                            "column": name,
                            "index": idx,
                            "expected": dominant,
                            "actual": kind,
                        }
                    )
    anomalies["type_drift"].sort(key=lambda d: (d["line"], d["index"]))
    return report


def profile_csv_json(text: str, **kwargs: Any) -> str:
    """Return the profile as a canonical JSON string."""
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
