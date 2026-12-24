"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module, infers a
type for every column (``int``, ``float``, ``bool``, ``iso_date`` or
``string``) and reports null rates, distinct counts and min/max bounds.  It
also flags data-quality anomalies:

* ``duplicate_header`` - a header name used by more than one column;
* ``ragged_row`` - a record whose field count differs from the header;
* ``type_drift`` - a non-null value that does not fit its column's type;
* ``high_null`` - a column whose null rate exceeds ``null_threshold``.

Row-level anomalies carry the exact 1-based physical line on which the record
starts (blank lines and multi-line quoted fields are accounted for).  Short
ragged rows contribute nulls for their missing cells; surplus cells are
ignored.  The report contains only dicts, lists, strings, numbers, booleans
and ``None``, with columns in header order, so it is JSON-serializable and
identical across runs for the same input.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

TYPES: Tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
SNIFF_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_SIZE = 65536

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

Record = Tuple[int, List[str]]


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify(value: str) -> str:
    """Return the narrowest type name for a single non-null cell value."""
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in BOOL_TOKENS:
        return "bool"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _coerce(value: str, column_type: str) -> Any:
    text = value.strip()
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return BOOL_TOKENS[text.lower()]
    return text  # ISO dates and strings order correctly as text


def _infer_type(kinds: Counter) -> str:
    if not kinds:
        return "string"
    counts = dict(kinds)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    return max(TYPES, key=lambda name: (counts.get(name, 0), -TYPES.index(name)))


def detect_dialect(text: str, delimiter: Optional[str] = None) -> Dict[str, str]:
    """Return the delimiter and quote character to parse ``text`` with."""
    if delimiter is not None:
        return {"delimiter": delimiter, "quotechar": '"'}
    try:
        sniffed = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_SIZE], delimiters=SNIFF_DELIMITERS)
    except csv.Error:
        return {"delimiter": ",", "quotechar": '"'}
    return {"delimiter": sniffed.delimiter, "quotechar": sniffed.quotechar or '"'}


def _read_records(text: str, dialect: Dict[str, str]) -> List[Record]:
    """Parse ``text`` into ``(start_line, fields)`` pairs, skipping blank lines."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: List[Record] = []
    previous_end = 0
    for fields in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def _profile_column(
    index: int, name: str, rows: List[Record], null_threshold: float
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
    values = [(line, value) for line, value in cells if not is_null(value)]
    kinds = [(line, value, classify(value)) for line, value in values]
    column_type = _infer_type(Counter(kind for _, _, kind in kinds))

    conforming = [_coerce(value, column_type) for _, value, kind in kinds if _conforms(kind, column_type)]
    null_count = len(cells) - len(values)
    null_rate = round(null_count / len(cells), 6) if cells else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value.strip() for _, value in values}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
    }

    drift = [
        {
            "type": "type_drift",
            "line": line,
            "column": name,
            "index": index,
            "value": value,
            "expected": column_type,
            "actual": kind,
        }
        for line, value, kind in kinds
        if not _conforms(kind, column_type)
    ]
    high_null = []
    if null_rate > null_threshold:
        high_null.append(
            {"type": "high_null", "column": name, "index": index, "null_rate": null_rate}
        )
    return profile, drift + high_null


def profile_csv(
    text: str, *, delimiter: Optional[str] = None, null_threshold: float = 0.5
) -> Dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  ``delimiter`` overrides dialect
    sniffing; ``null_threshold`` is the null rate above which a column is
    reported as ``high_null``.
    """
    dialect = detect_dialect(text, delimiter)
    records = _read_records(text, dialect)
    report: Dict[str, Any] = {
        "dialect": dialect,
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    anomalies: List[Dict[str, Any]] = []
    positions: Dict[str, List[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {"type": "duplicate_header", "line": header_line, "column": name, "indexes": indexes}
            )

    row_anomalies: List[Dict[str, Any]] = [
        {"type": "ragged_row", "line": line, "expected": len(header), "actual": len(fields)}
        for line, fields in rows
        if len(fields) != len(header)
    ]
    column_anomalies: List[Dict[str, Any]] = []
    for index, name in enumerate(header):
        profile, found = _profile_column(index, name, rows, null_threshold)
        report["columns"].append(profile)
        for anomaly in found:
            target = row_anomalies if anomaly["type"] == "type_drift" else column_anomalies
            target.append(anomaly)

    row_anomalies.sort(key=lambda item: (item["line"], item.get("index", -1)))
    report["anomalies"] = anomalies + row_anomalies + column_anomalies
    return report
