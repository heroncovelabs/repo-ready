"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` sniffs the delimiter, reads the first non-blank row as the
header, and profiles every column in header order: inferred type (``int``,
``float``, ``bool``, ``iso_date`` or ``string``), null rate, distinct count
and min/max bounds.  It also reports data-quality anomalies:

* ragged rows whose cell count differs from the header,
* duplicate header names,
* high-null columns whose null rate reaches a threshold,
* type-drift rows whose value does not match the column's inferred type.

Line numbers are 1-based physical lines of the input; a row spanning several
lines (quoted newlines) is reported at the line where it starts.  Blank lines
are skipped.  The report contains only plain ``dict``/``list``/``str``/
``int``/``float``/``bool``/``None`` values, so it is JSON-serializable, and it
depends only on the input text and arguments.  Only the stdlib ``csv`` module
is used for parsing.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
BOOL_TOKENS = {"true": True, "false": False, "yes": True, "no": False}
SNIFF_DELIMITERS = ",;\t|"
DEFAULT_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_SAMPLE_LINES = 20


def infer_value_type(value: str) -> str | None:
    """Return the type of a single stripped cell, or ``None`` for a null."""
    if value.lower() in NULL_TOKENS:
        return None
    if value.lower() in BOOL_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def sniff_dialect(text: str) -> dict[str, str]:
    """Return the detected ``delimiter`` and ``quotechar`` for ``text``.

    Falls back to comma and double quote when the sample is ambiguous.
    """
    sample = "\n".join(text.splitlines()[:_SNIFF_SAMPLE_LINES])
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=SNIFF_DELIMITERS)
    except csv.Error:
        return {"delimiter": ",", "quotechar": '"'}
    return {"delimiter": sniffed.delimiter, "quotechar": sniffed.quotechar or '"'}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` overrides sniffing.  A column is flagged as high-null when
    it has data rows and its null rate is at least ``null_threshold``.
    """
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    dialect = sniff_dialect(text)
    if delimiter is not None:
        dialect["delimiter"] = delimiter

    header_line, header, rows = _read_rows(text, dialect)
    width = len(header)
    ragged_rows = [
        {"line": line, "expected": width, "actual": len(cells)}
        for line, cells in rows
        if len(cells) != width
    ]

    columns: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        column_cells = [
            (line, cells[index].strip() if index < len(cells) else "") for line, cells in rows
        ]
        profile, drift = _profile_column(index, name, column_cells)
        columns.append(profile)
        type_drift.extend(drift)
        if rows and profile["null_rate"] >= null_threshold:
            high_null_columns.append(
                {"column": index, "name": name, "null_rate": profile["null_rate"]}
            )
    type_drift.sort(key=lambda item: (item["line"], item["column"]))

    return {
        "dialect": dialect,
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": _duplicate_headers(header, header_line),
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }


def _read_rows(
    text: str, dialect: dict[str, str]
) -> tuple[int | None, list[str], list[tuple[int, list[str]]]]:
    """Return the header line, header cells and ``(start_line, cells)`` rows."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    header_line: int | None = None
    header: list[str] = []
    rows: list[tuple[int, list[str]]] = []
    consumed = 0
    for cells in reader:
        start_line = consumed + 1
        consumed = reader.line_num
        if not any(cell.strip() for cell in cells):
            continue
        if header_line is None:
            header_line = start_line
            header = [cell.strip() for cell in cells]
        else:
            rows.append((start_line, cells))
    return header_line, header, rows


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the profile and type-drift entries for one column."""
    typed = [(line, value, infer_value_type(value)) for line, value in cells]
    present = [(line, value, kind) for line, value, kind in typed if kind is not None]
    column_type = _column_type([kind for _, _, kind in present])

    conforming: list[Any] = []
    drift: list[dict[str, Any]] = []
    for line, value, kind in present:
        if _conforms(kind, column_type):
            conforming.append(_convert(value, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "column": index,
                    "name": name,
                    "expected": column_type,
                    "actual": kind,
                    "value": value,
                }
            )

    null_count = len(typed) - len(present)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / len(typed), 6) if typed else 0.0,
        "distinct_count": len({value for _, value, _ in present}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
    }
    return profile, drift


def _column_type(kinds: list[str]) -> str:
    """Return the majority kind, widening ``int`` into ``float`` when both occur.

    Ties go to the kind seen first; a column without values is ``string``.
    """
    if not kinds:
        return "string"
    if "float" in kinds:
        kinds = ["float" if kind == "int" else kind for kind in kinds]
    counts = Counter(kinds)
    return max(counts, key=lambda kind: (counts[kind], -kinds.index(kind)))


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return BOOL_TOKENS[value.lower()]
    return value


def _duplicate_headers(header: list[str], header_line: int | None) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    return [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]
