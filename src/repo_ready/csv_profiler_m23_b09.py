"""Deterministic CSV dialect and schema profiling."""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable, Iterator
from datetime import date
from itertools import islice
from typing import Any

_DELIMITERS = (",", "\t", ";", "|")
_DEFAULT_NULLS = ("", "null", "na", "n/a", "none")
_INTEGER = re.compile(r"[+-]?[0-9]+")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

def _records(
    text: str, delimiter: str, *, strict: bool
) -> Iterator[tuple[int, list[str]]]:
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=strict)
    while True:
        line = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            return
        if row:
            yield line, row

def _infer_delimiter(text: str) -> str:
    """Rank delimiters by how often data widths agree with a multi-field header."""
    best_delimiter = ","
    best_score = (-1, -1)
    for delimiter in _DELIMITERS:
        records = _records(text, delimiter, strict=False)
        try:
            _, header = next(records, (0, []))
            if len(header) < 2:
                continue
            widths = [len(row) for _, row in islice(records, 50)]
        except csv.Error:
            # A wrong delimiter can make a whole record look like one huge field.
            continue
        score = (
            sum(width == len(header) for width in widths),
            sum(width > 1 for width in widths),
        )
        if score > best_score:
            best_delimiter, best_score = delimiter, score
    return best_delimiter

def _classify(value: str) -> tuple[str, str | int | float | bool]:
    lower = value.lower()
    if lower in {"true", "false"}:
        return "bool", lower == "true"
    if _INTEGER.fullmatch(value):
        try:
            return "int", int(value)
        except ValueError:
            # Python limits conversion of extremely long integer literals.
            return "string", value
    if _NUMBER.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
    if _ISO_DATE.fullmatch(value):
        try:
            return "iso_date", date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    return "string", value

def _column_type(kinds: list[str]) -> str:
    total = len(kinds)
    floats = kinds.count("float")
    ints = kinds.count("int")
    if 2 * (ints + floats) > total:
        return "float" if floats else "int"
    for kind in ("bool", "iso_date"):
        if 2 * kinds.count(kind) > total:
            return kind
    return "string"

def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
    null_values: Iterable[str] = _DEFAULT_NULLS,
) -> dict[str, Any]:
    """Profile CSV text whose first nonblank record is the header.

    Inference considers comma, tab, semicolon, and pipe in that order when
    scores tie. CSV quoting uses the standard double-quote convention.
    Blank physical lines outside quotes are ignored. Malformed CSV quoting
    that the strict standard-library reader rejects raises ``csv.Error``.

    Header names and data cells are stripped; null markers are matched
    case-insensitively. Distinct counts use non-null text, so ``01`` and ``1``
    are distinct. Missing ragged-row cells count as null; extra cells have no
    schema position and are ignored after reporting the ragged row.

    A non-string type requires a strict majority of non-null values. Integers
    and floats vote together; any float in a numeric-majority column promotes
    it to float. Incompatible cells in typed columns are reported as drift
    and excluded from bounds, but still count as non-null and distinct.
    Empty, tied, and otherwise mixed columns default to string. String bounds
    are lexicographic, and ISO date bounds are returned as YYYY-MM-DD strings.

    Columns and anomalies use one-based column positions. Line numbers are
    one-based physical record starts. High-null anomalies point to the header
    and also list the affected data lines. Column anomalies are emitted in
    header order, followed by row anomalies in input and then column order.
    """
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is not None and (
        len(delimiter) != 1 or delimiter in {'"', "\r", "\n"}
    ):
        raise ValueError("delimiter must be one character other than a quote or newline")

    text = text.removeprefix("\ufeff")
    separator = delimiter if delimiter is not None else _infer_delimiter(text)
    records = _records(text, separator, strict=True)
    header_line, header = next(records, (None, []))
    names = [name.strip() for name in header]
    width = len(names)
    null_markers = {value.strip().casefold() for value in null_values}

    columns: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    report = {
        "dialect": {"delimiter": separator, "quotechar": '"', "doublequote": True},
        "header": names,
        "header_line": header_line,
        "row_count": 0,
        "columns": columns,
        "anomalies": anomalies,
    }
    if header_line is None:
        return report

    cells: list[list[tuple[int, str, str, str | int | float | bool]]] = [
        [] for _ in names
    ]
    null_lines: list[list[int]] = [[] for _ in names]
    row_anomalies: list[dict[str, Any]] = []
    row_count = 0
    for line, row in records:
        row_count += 1
        if len(row) != width:
            row_anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "expected_fields": width,
                "actual_fields": len(row),
            })
        for index in range(width):
            if index >= len(row):
                null_lines[index].append(line)
                continue
            value = row[index].strip()
            if value.casefold() in null_markers:
                null_lines[index].append(line)
                continue
            kind, parsed = _classify(value)
            cells[index].append((line, value, kind, parsed))

    report["row_count"] = row_count
    first_position: dict[str, int] = {}
    for position, (name, observed, missing) in enumerate(
        zip(names, cells, null_lines), start=1
    ):
        column_type = _column_type([kind for _, _, kind, _ in observed])
        bounds = []
        for line, raw, kind, parsed in observed:
            if column_type == "string":
                bounds.append(raw)
            elif kind == column_type or (column_type == "float" and kind == "int"):
                bounds.append(parsed)
            else:
                row_anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "column_index": position,
                    "expected_type": column_type,
                    "actual_type": kind,
                    "value": raw,
                })

        null_count = len(missing)
        null_rate = null_count / row_count if row_count else 0.0
        columns.append({
            "name": name,
            "column_index": position,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({raw for _, raw, _, _ in observed}),
            "min": min(bounds, default=None),
            "max": max(bounds, default=None),
        })
        if name in first_position:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "column": name,
                "column_index": position,
                "first_column_index": first_position[name],
            })
        else:
            first_position[name] = position
        if null_count and null_rate >= high_null_threshold:
            anomalies.append({
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "column_index": position,
                "null_rate": null_rate,
                "null_lines": missing,
            })

    anomalies.extend(sorted(
        row_anomalies, key=lambda item: (item["line"], item.get("column_index", 0))
    ))
    return report
