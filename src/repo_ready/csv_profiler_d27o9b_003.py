"""Deterministic CSV dialect, schema, and data-quality profiling."""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date
from itertools import islice
from typing import Any

__all__ = ["profile_csv"]

_DELIMITERS = (",", "\t", ";", "|")
_DIALECT_SAMPLE_RECORDS = 64
_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_INTEGER = re.compile(r"[+-]?[0-9]+")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

_Record = tuple[int, list[str]]
_Value = int | float | bool | str

def _records(text: str, delimiter: str, quotechar: str) -> Iterator[_Record]:
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quotechar=quotechar,
    )
    previous_end = 0
    for cells in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if cells:  # Ignore empty physical lines, but not records of empty fields.
            yield start, cells

def _infer_delimiter(text: str, quotechar: str) -> str:
    best = ","
    best_score = (-1.0, -1)
    for candidate in _DELIMITERS:
        if candidate == quotechar:
            continue
        try:
            sample = list(islice(_records(text, candidate, quotechar), _DIALECT_SAMPLE_RECORDS))
        except csv.Error:
            continue
        if not sample or len(sample[0][1]) < 2:
            continue
        width = len(sample[0][1])
        matches = sum(len(cells) == width for _, cells in sample[1:])
        score = (matches / max(1, len(sample) - 1), matches)
        if score > best_score:
            best, best_score = candidate, score
    if best == quotechar:
        return next(candidate for candidate in _DELIMITERS if candidate != quotechar)
    return best

def _parse_cell(text: str) -> tuple[str, _Value]:
    folded = text.casefold()
    if folded in {"true", "false"}:
        return "bool", folded == "true"
    if _INTEGER.fullmatch(text):
        try:
            return "int", int(text)
        except ValueError:
            # Python may limit conversion of very long decimal integers.
            return "string", text
    if _NUMBER.fullmatch(text):
        value = float(text)
        if math.isfinite(value):
            return "float", value
    if _ISO_DATE.fullmatch(text):
        try:
            return "iso_date", date.fromisoformat(text).isoformat()
        except ValueError:
            pass
    return "string", text

def _profile_column(
    index: int,
    name: str,
    header_line: int,
    rows: list[_Record],
    high_null_threshold: float,
    anomalies: list[dict[str, Any]],
) -> dict[str, Any]:
    distinct: set[str] = set()
    parsed: list[tuple[int, str, _Value]] = []
    families: Counter[str] = Counter()
    null_count = 0
    has_float = False

    for line, cells in rows:
        text = cells[index].strip() if index < len(cells) else ""
        if text.casefold() in _NULL_TOKENS:
            null_count += 1
            continue
        distinct.add(text)
        kind, value = _parse_cell(text)
        parsed.append((line, kind, value))
        families["int" if kind == "float" else kind] += 1
        has_float |= kind == "float"

    # Counter preserves first observation order when counts tie.
    inferred = families.most_common(1)[0][0] if families else "string"
    if inferred == "int" and has_float:
        inferred = "float"

    minimum = maximum = None
    for line, kind, value in parsed:
        if kind == inferred or (inferred == "float" and kind == "int"):
            if minimum is None or value < minimum:
                minimum = value
            if maximum is None or value > maximum:
                maximum = value
        else:
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "column_index": index + 1,
                    "expected_type": inferred,
                    "actual_type": kind,
                }
            )

    null_rate = null_count / len(rows) if rows else 0.0
    if null_count and null_rate >= high_null_threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "column_index": index + 1,
                "null_rate": null_rate,
            }
        )
    return {
        "name": name,
        "index": index + 1,
        "type": inferred,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len(distinct),
        "min": minimum,
        "max": maximum,
    }

def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    quotechar: str = '"',
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile header-first CSV text and return a JSON-serializable dictionary.

    When no delimiter is supplied, choose among comma, tab, semicolon, and pipe
    by matching the header width in a bounded record sample. Ties use that
    candidate order. Quoted fields use standard doubled-quote escaping.

    Blank physical lines outside quoted fields are ignored. Missing trailing
    cells count as null; extra cells are reported but not profiled. Values are
    trimmed. Empty cells and case-insensitive NA, N/A, NULL, and NONE are null.
    Distinct counts use non-null text before type conversion, including drift.

    The most frequent non-null type wins, with ties resolved by first appearance.
    Int and float vote as one family, promoted to float if it contains a float.
    All-null columns default to string. Bounds use only values compatible with
    the inferred type, and are None when there are none. ISO dates are emitted as
    YYYY-MM-DD strings, and string bounds use lexicographic order.

    Columns stay in header order. Anomalies are sorted by physical start line
    and then column position. Both are 1-based; header-level anomalies point to
    the header, and a high-null rate must meet or exceed the configured threshold.
    """
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if len(quotechar) != 1 or quotechar in "\r\n":
        raise ValueError("quotechar must be one non-newline character")
    if delimiter is not None and (
        len(delimiter) != 1 or delimiter in "\r\n" or delimiter == quotechar
    ):
        raise ValueError("delimiter must be one non-newline character distinct from quotechar")

    text = text.removeprefix("\ufeff")
    if delimiter is None:
        delimiter = _infer_delimiter(text, quotechar)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar, "doublequote": True},
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not text.strip() and delimiter not in text:
        return report

    records = _records(text, delimiter, quotechar)
    header = next(records, None)
    if header is None:
        return report

    header_line, names = header
    names = [name.strip() for name in names]
    anomalies: list[dict[str, Any]] = report["anomalies"]
    first_positions: dict[str, int] = {}
    for position, name in enumerate(names, start=1):
        if name in first_positions:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "column_index": position,
                    "first_column_index": first_positions[name],
                }
            )
        else:
            first_positions[name] = position

    rows = list(records)
    report["row_count"] = len(rows)
    for line, cells in rows:
        if len(cells) != len(names):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected_fields": len(names),
                    "actual_fields": len(cells),
                }
            )

    report["columns"] = [
        _profile_column(index, name, header_line, rows, high_null_threshold, anomalies)
        for index, name in enumerate(names)
    ]
    anomalies.sort(key=lambda item: (item["line"], item.get("column_index", 0), item["kind"]))
    return report
