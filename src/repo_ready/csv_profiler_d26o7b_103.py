"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module, infers a
type for every column (``int``, ``float``, ``bool``, ``iso_date`` or
``string``) and reports null rates, distinct counts and min/max bounds.  It
also flags ragged rows, duplicate header names, high-null columns and
type-drift cells, always citing exact 1-based physical line numbers.

The returned report contains only JSON-serializable values, columns appear in
header order and every anomaly list is sorted, so the same input always
yields the same report.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date

NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
BOOL_TOKENS = {"true": True, "false": False, "yes": True, "no": False}
CANDIDATE_DELIMITERS = ",;\t|"

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# On a count tie the more general type wins.
_TIE_PREFERENCE = ("string", "iso_date", "bool", "float", "int")


def _classify(value: str) -> str | None:
    """Return the type name of a stripped cell, or ``None`` for nulls."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in BOOL_TOKENS:
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if _DATE_RE.match(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _compatible(actual: str, expected: str) -> bool:
    return actual == expected or (actual == "int" and expected == "float") or expected == "string"


def _convert(value: str, kind: str):
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return BOOL_TOKENS[value.lower()]
    return value


def _infer_type(counts: dict[str, int]) -> str:
    if not counts:
        return "string"
    merged = dict(counts)
    if "float" in merged and "int" in merged:
        merged["float"] += merged.pop("int")
    return max(merged, key=lambda kind: (merged[kind], -_TIE_PREFERENCE.index(kind)))


def _detect_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _records(text: str, delimiter: str):
    """Yield ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if fields and any(field.strip() for field in fields):
            yield start, [field.strip() for field in fields]


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` defaults to auto-detection among ``, ; TAB |``.  A column is
    reported as high-null when its null rate is strictly above
    ``high_null_threshold``.
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    records = list(_records(text, delimiter))
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies["duplicate_headers"].append({"line": header_line, "name": name, "indices": indices})

    cells: list[list[tuple[int, str, str | None]]] = [[] for _ in header]
    null_lines: list[list[int]] = [[] for _ in header]
    for line, fields in rows:
        if len(fields) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(fields)})
        for index in range(width):
            value = fields[index] if index < len(fields) else ""
            kind = _classify(value)
            if kind is None:
                null_lines[index].append(line)
            else:
                cells[index].append((line, value, kind))

    for index, name in enumerate(header):
        counts: dict[str, int] = {}
        for _, _, kind in cells[index]:
            counts[kind] = counts.get(kind, 0) + 1
        inferred = _infer_type(counts)
        conforming = []
        for line, value, kind in cells[index]:
            if _compatible(kind, inferred):
                conforming.append(_convert(value, inferred))
            else:
                anomalies["type_drift"].append(
                    {"line": line, "column": name, "index": index, "expected": inferred, "actual": kind, "value": value}
                )
        null_rate = round(len(null_lines[index]) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": inferred,
                "type_counts": dict(sorted(counts.items())),
                "null_count": len(null_lines[index]),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells[index]}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )
        if rows and null_rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "index": index, "null_rate": null_rate, "lines": null_lines[index]}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report
