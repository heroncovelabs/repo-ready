"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.  Blank (empty or whitespace-only) lines are
skipped but still count towards line numbers.

Dialect
-------
Unless ``delimiter`` is given, the delimiter and quote character are sniffed
with :class:`csv.Sniffer` among ``,``, ``;``, tab and ``|``; when sniffing
fails the default ``,`` / ``"`` dialect is used.

Value types
-----------
Each cell is stripped of surrounding whitespace.  Empty cells and the
case-insensitive tokens ``na``, ``n/a``, ``null`` and ``none`` are nulls.
Other values are classified, in this order, as:

``bool``      ``true``, ``false``, ``yes`` or ``no`` (case-insensitive)
``int``       optional sign followed by digits
``float``     a finite decimal or exponent number
``iso_date``  a valid ``YYYY-MM-DD`` calendar date
``string``    anything else

Column type
-----------
When a column holds both ``int`` and ``float`` values, its ints count as
floats.  The column type is the kind held by strictly more non-null values
than any other kind; ties and columns without non-null values are
``string``.  ``min`` and ``max`` are computed over the values of the column
type only (numbers numerically, everything else by its text) and are
``None`` when there are none.

Anomalies
---------
``ragged_rows``
    Rows whose cell count differs from the header.  Missing cells are nulls;
    extra cells are ignored.
``duplicate_headers``
    Header names used by more than one column.
``high_null_columns``
    Columns whose null rate is at least ``null_threshold`` (only when there
    is at least one data row).
``type_drift``
    Non-null cells whose kind differs from a non-``string`` column type.

Every line number is the 1-based physical line on which the record starts,
so quoted fields spanning several lines are handled.  Reports contain only
dicts, lists, strings, numbers, booleans and ``None``; columns follow header
order and anomaly lists are sorted by line, then column.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPE_ORDER", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_BOM = chr(0xFEFF)
_SNIFF_DELIMITERS = ",;\t|"
_BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a raw cell, or ``None`` when it is a null."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in _BOOL_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_dialect(text: str, delimiter: str | None) -> tuple[str, str]:
    if delimiter is not None:
        return delimiter, '"'
    try:
        sniffed = csv.Sniffer().sniff(text, delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return sniffed.delimiter, sniffed.quotechar or '"'


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row and not (len(row) == 1 and not row[0].strip()):
            records.append((start_line, row))
    return records


def _column_type(kinds: Counter) -> str:
    ranked = kinds.most_common()
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return "string"
    return ranked[0][0]


def _bound_key(column_type: str, text: str):
    if column_type in ("int", "float"):
        return float(text)
    if column_type == "bool":
        return _BOOL_TOKENS[text.lower()]
    return text


def _bound_value(column_type: str, text: str):
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_TOKENS[text.lower()]
    return text


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict]]:
    classified = [(line, value.strip(), classify_value(value)) for line, value in cells]
    present_kinds = {kind for _, _, kind in classified if kind is not None}
    if {"int", "float"} <= present_kinds:
        classified = [
            (line, text, "float" if kind == "int" else kind) for line, text, kind in classified
        ]
    kinds = Counter(kind for _, _, kind in classified if kind is not None)
    column_type = _column_type(kinds)
    null_count = row_count - sum(kinds.values())
    typed = [text for _, text, kind in classified if kind == column_type]
    lowest = min(typed, key=lambda text: _bound_key(column_type, text), default=None)
    highest = max(typed, key=lambda text: _bound_key(column_type, text), default=None)
    drift = []
    if column_type != "string":
        drift = [
            {
                "line": line,
                "column": index,
                "name": name,
                "value": text,
                "expected": column_type,
                "actual": kind,
            }
            for line, text, kind in classified
            if kind is not None and kind != column_type
        ]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({text for _, text, kind in classified if kind is not None}),
        "min": None if lowest is None else _bound_value(column_type, lowest),
        "max": None if highest is None else _bound_value(column_type, highest),
        "type_counts": {kind: kinds[kind] for kind in TYPE_ORDER if kinds[kind]},
    }
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    text = text.removeprefix(_BOM)
    delimiter, quotechar = _sniff_dialect(text, delimiter)
    records = _read_records(text, delimiter, quotechar)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header": [],
        "row_count": 0,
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

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies = report["anomalies"]
    report["header"] = header
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(row)})

    drift = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        profile, column_drift = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] >= null_threshold:
            anomalies["high_null_columns"].append(
                {"column": index, "name": name, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["column"]))
    return report
