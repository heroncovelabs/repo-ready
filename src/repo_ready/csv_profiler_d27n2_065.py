"""Profile CSV text: infer the dialect and column schema, and flag anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still counted, so every
line number in the report is the exact 1-based physical line on which the
record starts (a quoted field may span several lines).

Dialect
-------
When no ``delimiter`` is given, it is the candidate (``,``, ``;``, tab,
``|``) that occurs most often in the first non-blank line, ties going to the
earlier candidate; ``,`` is used when none occurs.

Values
------
Values are stripped before classification.  A value is null when it is empty
or (case-insensitively) one of ``null``, ``none``, ``na``, ``n/a`` or
``nan``; cells missing from a short row are null too.  A non-null value is
classified as the first matching kind of:

``bool``
    ``true``/``false``/``yes``/``no``, case-insensitive.
``int``
    Optional sign followed by digits.
``float``
    A finite decimal number, optionally with an exponent.
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

Columns
-------
Each column's ``type`` is the kind shared by all of its non-null values,
where a mix of ``int`` and ``float`` widens to ``float``.  A column mixing
other kinds is typed ``string``, and its ``dominant_type`` is the most
frequent kind (ties broken in the order above).  An all-null column has type
``None``.  ``min``/``max`` cover the values of the dominant kind: numbers for
``int``/``float``, ISO strings for ``iso_date``, ``False``/``True`` for
``bool`` and lexicographic order for ``string``.  ``distinct_count`` counts
distinct non-null values; ``null_rate`` is rounded to six decimals.

Anomalies
---------
``duplicate_header``
    A header name (compared after stripping) used by more than one column.
``ragged_row``
    A data row whose field count differs from the header's.
``type_drift``
    A non-null value whose kind differs from its column's dominant kind.
``high_null``
    A column whose null rate is at least ``high_null_threshold``; ``lines``
    lists every row where it is null.

Anomalies are sorted by line, then kind, then column; ``high_null`` entries
have no single line and come last, in column order.  The report holds only
dicts, lists, strings, numbers, booleans and ``None``, so it is
JSON-serializable, and it is fully deterministic.
"""

import csv
import datetime
import io
import re
from collections import Counter

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPE_ORDER", "classify_value", "profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})
TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")

_BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = {"duplicate_header": 0, "ragged_row": 1, "type_drift": 2, "high_null": 3}


def classify_value(value: str) -> str | None:
    """Return the kind of a single CSV value, or ``None`` when it is null."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            datetime.date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sort_value(kind: str, text: str):
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return _BOOL_VALUES[text.lower()]
    return text


def _sniff_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    # ``max`` keeps the first candidate among equal counts.
    best = max(DELIMITER_CANDIDATES, key=first_line.count)
    return best if first_line.count(best) else ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        if fields:
            records.append((previous_line + 1, fields))
        previous_line = reader.line_num
    return records


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict], list[int]]:
    """Profile one column from its ``(line, value)`` cells.

    Returns the column profile, its type-drift anomalies and its null lines.
    """
    null_lines = []
    typed = []
    for line, value in cells:
        kind = classify_value(value)
        if kind is None:
            null_lines.append(line)
        else:
            typed.append((line, value.strip(), kind))

    counts = Counter(kind for _, _, kind in typed)
    if {"int", "float"} <= counts.keys():
        counts["float"] += counts.pop("int")
        typed = [(line, text, "float" if kind == "int" else kind) for line, text, kind in typed]

    dominant = min(counts, key=lambda kind: (-counts[kind], TYPE_ORDER.index(kind))) if counts else None
    column_type = dominant if len(counts) <= 1 else "string"
    bounds = [_sort_value(kind, text) for _, text, kind in typed if kind == dominant]
    drift = [
        {
            "kind": "type_drift",
            "line": line,
            "column": index,
            "name": name,
            "expected": dominant,
            "found": kind,
            "value": text,
            "message": f"column {name!r} expected {dominant} but found {kind} value {text!r}",
        }
        for line, text, kind in typed
        if kind != dominant
    ]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "dominant_type": dominant,
        "type_counts": {kind: counts[kind] for kind in TYPE_ORDER if counts[kind]},
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / row_count, 6) if row_count else 0.0,
        "distinct_count": len({text for _, text, _ in typed}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return profile, drift, null_lines


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    anomalies = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": indexes[0],
                    "name": name,
                    "columns": indexes,
                    "message": f"header {name!r} appears in columns {indexes}",
                }
            )

    for line, fields in rows:
        if len(fields) != len(names):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "expected": len(names),
                    "found": len(fields),
                    "message": f"row has {len(fields)} fields, expected {len(names)}",
                }
            )

    high_null = []
    for index, name in enumerate(names, start=1):
        cells = [(line, fields[index - 1] if index <= len(fields) else "") for line, fields in rows]
        profile, drift, null_lines = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        anomalies.extend(drift)
        if rows and profile["null_rate"] >= high_null_threshold:
            high_null.append(
                {
                    "kind": "high_null",
                    "line": None,
                    "column": index,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "lines": null_lines,
                    "message": f"column {name!r} is null in {len(null_lines)} of {len(rows)} rows",
                }
            )

    anomalies.sort(key=lambda item: (item["line"], _KIND_ORDER[item["kind"]], item["column"] or 0))
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=len(names),
        anomalies=anomalies + high_null,
    )
    return report
