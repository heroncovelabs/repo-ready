"""Profile the dialect, schema and data quality of CSV text.

:func:`profile_csv` parses the text with :mod:`csv` and returns a plain,
JSON-serializable dict. The first non-blank record is the header; empty and
whitespace-only lines are skipped. Cells are stripped of surrounding whitespace, and an empty cell or
one of ``NULL_TOKENS`` (case-insensitive) is null.

Column types are inferred from the non-null cells:

- ``int`` / ``float``: ASCII decimal numbers; integers also conform to a
  ``float`` column, and numbers beyond the float range are strings;
- ``bool``: ``true`` or ``false`` in any case (``0`` and ``1`` are integers);
- ``iso_date``: a valid ``YYYY-MM-DD`` calendar date;
- ``string``: everything else.

A column gets a non-string type when strictly more than half of its non-null
cells conform to it; the remaining cells are type drift. Otherwise the column
is ``string``, to which every cell conforms. The ``type_counts`` of a column
show the mix of cell types in either case.

Anomalies are ``ragged_rows``, ``duplicate_headers``, ``high_null_columns`` and
``type_drift``. Line numbers are 1-based physical lines; a record spanning
several lines is identified by the line it starts on. Column ``index`` values
are 0-based.

Only the Python standard library is used, and equal input always produces an
equal report.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Iterator
from datetime import date
from itertools import islice

__all__ = ["COLUMN_TYPES", "DELIMITERS", "NULL_TOKENS", "profile_csv", "render_json"]

COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

# Candidate delimiters; earlier ones win when the text fits several equally well.
DELIMITERS = (",", ";", "\t", "|")

# Lower-case spellings of a null cell.
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})

# Number of leading records examined to detect the delimiter.
_SAMPLE_RECORDS = 1000

_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+(?=[eE]))(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_LINE_END = re.compile(r"\r\n|\n|\r")
_SINGLE_QUOTE_OPEN = re.compile(r"(?:\A|[,;\t|\r\n]) *'")
_SINGLE_QUOTED = re.compile(r"(?:\A|[,;\t|\r\n]) *'(?:[^']|'')*'(?=[,;\t|\r\n]|\Z)")


def _records(text: str, delimiter: str, quotechar: str) -> Iterator[tuple[int, list[str]]]:
    """Yield the starting line and stripped cells of every record that is not a blank line."""
    raw = ""

    def lines() -> Iterator[str]:
        nonlocal raw
        for raw in io.StringIO(text, newline=""):
            yield raw

    reader = csv.reader(
        lines(),
        delimiter=delimiter,
        quotechar=quotechar,
        skipinitialspace=delimiter != " ",
    )
    line = 1
    for row in reader:
        cells = [cell.strip() for cell in row]
        # A quoted empty cell is a record; a line of only whitespace is not.
        if cells and (cells != [""] or raw.strip()):
            yield line, cells
        line = reader.line_num + 1


def _detect_quotechar(text: str) -> str:
    """Return ``'`` only when it consistently encloses fields and ``"`` is unused."""
    if '"' in text:
        return '"'
    opened = len(_SINGLE_QUOTE_OPEN.findall(text))
    return "'" if opened and opened == len(_SINGLE_QUOTED.findall(text)) else '"'


def _detect_delimiter(text: str, quotechar: str) -> str:
    """Return the candidate splitting most records to the width of the header."""
    best = DELIMITERS[0]
    best_score = (0, 0)
    for delimiter in DELIMITERS:
        try:
            sample = list(islice(_records(text, delimiter, quotechar), _SAMPLE_RECORDS))
        except csv.Error:
            continue
        widths = [len(row) for _, row in sample]
        if not widths or widths[0] < 2:
            continue
        score = (widths.count(widths[0]), widths[0])
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _detect_line_terminator(text: str) -> str | None:
    ends = _LINE_END.findall(text)
    return max(("\n", "\r\n", "\r"), key=ends.count) if ends else None


def _parse(text: str) -> tuple[str, int | float | bool | str]:
    """Return the narrowest type of a non-null cell and its comparable value."""
    is_int = _INT.fullmatch(text) is not None
    if is_int or _FLOAT.fullmatch(text):
        number = float(text)
        if math.isfinite(number):
            if not is_int:
                return "float", number
            try:
                return "int", int(text)
            except ValueError:  # more digits than the interpreter converts
                pass
    elif text.lower() in ("true", "false"):
        return "bool", text.lower() == "true"
    elif _ISO_DATE.fullmatch(text):
        try:
            return "iso_date", date.fromisoformat(text).isoformat()
        except ValueError:  # not a calendar date
            pass
    return "string", text


def _infer_type(counts: dict[str, int]) -> str:
    total = sum(counts.values())
    if 2 * (counts["int"] + counts["float"]) > total:
        return "float" if counts["float"] else "int"
    for name in ("bool", "iso_date"):
        if 2 * counts[name] > total:
            return name
    return "string"


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict, list[int], list[dict]]:
    """Return the profile, null cell lines and type-drift records of one column."""
    null_lines = [line for line, text in cells if text.lower() in NULL_TOKENS]
    values = [(line, text, *_parse(text)) for line, text in cells if text.lower() not in NULL_TOKENS]
    counts = dict.fromkeys(COLUMN_TYPES, 0)
    for _, _, kind, _ in values:
        counts[kind] += 1
    column_type = _infer_type(counts)

    bounds: list = []
    drift: list[dict] = []
    for line, text, kind, value in values:
        if column_type == "string":
            bounds.append(text)
        elif column_type == "float" and kind in ("int", "float"):
            bounds.append(float(value))
        elif kind == column_type:
            bounds.append(value)
        else:
            drift.append(
                {"line": line, "index": index, "name": name, "expected": column_type, "actual": kind, "value": text}
            )

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": counts,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / len(cells), 6) if cells else 0.0,
        "distinct_count": len({text for _, text, _, _ in values}),
        "min": min(bounds, default=None),
        "max": max(bounds, default=None),
    }
    return profile, null_lines, drift


def _duplicate_headers(line: int, header: list[str]) -> list[dict]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    return [
        {"line": line, "name": name, "indexes": indexes} for name, indexes in positions.items() if len(indexes) > 1
    ]


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` whose first non-blank record is the header.

    ``delimiter`` is detected among ``DELIMITERS`` unless given. A column is
    high-null when its null rate is at least ``high_null_threshold``.

    Returns a dict with ``dialect`` (``delimiter``, ``quotechar`` and the most
    common ``line_terminator``, ``None`` for text without one),
    ``header_line`` (``None`` without a header), ``row_count`` (data rows),
    ``columns`` in header order and ``anomalies``. Each column has ``index``,
    ``name``, ``type``, ``type_counts``, ``null_count``, ``null_rate`` (rounded
    to 6 digits), ``distinct_count`` (distinct non-null cell texts) and
    ``min``/``max`` over the cells conforming to its type (``None`` without
    any; strings compare by code point).

    Cells missing from a short row count as null and cells beyond the header
    width are not profiled; both make the row ragged. Column anomalies are in
    column order, then line order; ragged rows are in line order.

    Raises:
        TypeError: When ``text`` is not a string.
        ValueError: When ``delimiter`` or ``high_null_threshold`` is invalid or
            :mod:`csv` cannot parse the text.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if delimiter is not None and (
        not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\r\n\"'"
    ):
        raise ValueError("delimiter must be a single character other than a quote or line break")
    if not 0 < high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be greater than 0 and at most 1")

    text = text.removeprefix("\ufeff")
    quotechar = _detect_quotechar(text)
    if delimiter is None:
        delimiter = _detect_delimiter(text, quotechar)
    try:
        records = list(_records(text, delimiter, quotechar))
    except csv.Error as exc:
        raise ValueError(f"cannot parse CSV: {exc}") from exc

    header_line, header = records[0] if records else (None, [])
    rows = records[1:]
    width = len(header)

    columns: list[dict] = []
    high_null: list[dict] = []
    type_drift: list[dict] = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        profile, null_lines, drift = _profile_column(index, name, cells)
        columns.append(profile)
        type_drift.extend(drift)
        if cells and len(null_lines) / len(cells) >= high_null_threshold:
            high_null.append(
                {
                    "line": header_line,
                    "index": index,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "null_lines": null_lines,
                }
            )

    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": quotechar,
            "line_terminator": _detect_line_terminator(text),
        },
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": [
                {"line": line, "expected": width, "actual": len(row)} for line, row in rows if len(row) != width
            ],
            "duplicate_headers": _duplicate_headers(header_line, header) if header_line is not None else [],
            "high_null_columns": high_null,
            "type_drift": type_drift,
        },
    }


def render_json(report: dict) -> str:
    """Render a :func:`profile_csv` report as stable, newline-terminated JSON."""
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
