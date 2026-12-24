"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a plain ``dict`` that is JSON-serializable and fully deterministic:
columns appear in header order and every anomaly list is ordered by line
number (then column position).

Each non-null cell is classified as one of ``int``, ``float``, ``bool``,
``iso_date`` (``YYYY-MM-DD``) or ``string``.  A column's type is the common
type of its cells, where ``int`` widens to ``float`` and any other mixture
falls back to ``string``.  Columns without non-null cells are ``string``.

Detected anomalies, all reported with 1-based physical line numbers:

* ``ragged_rows``: data rows whose cell count differs from the header.
  Missing trailing cells count as nulls; extra cells are ignored.
* ``duplicate_headers``: header names used by more than one column.
* ``high_null_columns``: columns whose null rate reaches the threshold.
* ``type_drift``: cells whose type is incompatible with the column's most
  common cell type.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

INT = "int"
FLOAT = "float"
BOOL = "bool"
ISO_DATE = "iso_date"
STRING = "string"

DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none", "nan"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 64 * 1024
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "false": False}


def classify_value(value: str) -> tuple[str, Any]:
    """Return ``(type, parsed value)`` for a non-null, stripped cell."""
    if _INT_RE.fullmatch(value):
        return INT, int(value)
    if _FLOAT_RE.fullmatch(value):
        return FLOAT, float(value)
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
        return BOOL, _BOOL_VALUES[lowered]
    if _ISO_DATE_RE.fullmatch(value):
        try:
            return ISO_DATE, date.fromisoformat(value)
        except ValueError:
            pass
    return STRING, value


def _unify(types: set[str]) -> str:
    if not types:
        return STRING
    if len(types) == 1:
        return next(iter(types))
    if types == {INT, FLOAT}:
        return FLOAT
    return STRING


def _compatible(found: str, expected: str) -> bool:
    return found == expected or {found, expected} == {INT, FLOAT}


def _json_bound(value: Any) -> Any:
    return value.isoformat() if isinstance(value, date) else value


def _sniff_dialect(text: str) -> tuple[str, str]:
    try:
        dialect = csv.Sniffer().sniff(
            text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS
        )
    except csv.Error:
        return ",", '"'
    return dialect.delimiter, dialect.quotechar or '"'


def _read_rows(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start line, cells)`` for every non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar
    )
    rows = []
    previous_line = 0
    for cells in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if cells:
            rows.append((start_line, cells))
    return rows


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    null_tokens: frozenset[str],
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]]]:
    """Profile one column; return the profile, null lines and drift cells."""
    null_lines: list[int] = []
    typed: list[tuple[int, str, str, Any]] = []
    for line, raw in cells:
        value = (raw or "").strip()
        if value.lower() in null_tokens:
            null_lines.append(line)
        else:
            kind, parsed = classify_value(value)
            typed.append((line, value, kind, parsed))

    kinds = {kind for _, _, kind, _ in typed}
    column_type = _unify(kinds)
    drift: list[dict[str, Any]] = []
    if column_type == STRING and len(kinds) > 1:
        counts = Counter(kind for _, _, kind, _ in typed)
        first_seen = {}
        for _, _, kind, _ in typed:
            first_seen.setdefault(kind, len(first_seen))
        dominant = min(counts, key=lambda kind: (-counts[kind], first_seen[kind]))
        drift = [
            {
                "line": line,
                "column": index,
                "name": name,
                "expected": dominant,
                "found": kind,
                "value": value,
            }
            for line, value, kind, _ in typed
            if not _compatible(kind, dominant)
        ]

    if column_type == STRING:
        bounds = [value for _, value, _, _ in typed]
    elif column_type == FLOAT:
        bounds = [float(parsed) for _, _, _, parsed in typed]
    else:
        bounds = [parsed for _, _, _, parsed in typed]

    row_count = len(cells)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _, _ in typed}),
        "min": _json_bound(min(bounds)) if bounds else None,
        "max": _json_bound(max(bounds)) if bounds else None,
    }
    return profile, null_lines, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    ``delimiter`` is sniffed among ``, ; TAB |`` when not given.  Cells whose
    stripped, lower-cased value is in ``null_tokens`` count as null.  Columns
    with a null rate of at least ``high_null_threshold`` are reported.
    """
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter, quotechar = _sniff_dialect(text)
    else:
        quotechar = '"'
    rows = _read_rows(text, delimiter, quotechar)

    header_line, header = rows[0] if rows else (0, [])
    header = [name.strip() for name in header]
    data_rows = rows[1:]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"line": header_line, "name": name, "columns": columns}
        for name, columns in positions.items()
        if len(columns) > 1
    ]

    ragged_rows = [
        {"line": line, "expected": len(header), "found": len(cells)}
        for line, cells in data_rows
        if len(cells) != len(header)
    ]

    columns = []
    high_null_columns = []
    type_drift = []
    for index, name in enumerate(header, start=1):
        cells = [
            (line, row[index - 1] if index <= len(row) else None)
            for line, row in data_rows
        ]
        profile, null_lines, drift = _profile_column(index, name, cells, null_tokens)
        columns.append(profile)
        type_drift.extend(drift)
        if data_rows and profile["null_rate"] >= high_null_threshold:
            high_null_columns.append(
                {
                    "column": index,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "lines": null_lines,
                }
            )
    type_drift.sort(key=lambda item: (item["line"], item["column"]))

    return {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header": header,
        "row_count": len(data_rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }
