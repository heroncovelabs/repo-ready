"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.  Blank lines are skipped but still counted,
so every reported line number is the exact 1-based physical line on which a
record starts (a quoted field may span several lines).

Dialect
-------
Unless ``delimiter`` is given, the delimiter is sniffed with
:class:`csv.Sniffer` among ``,``, ``;``, tab and ``|``, falling back to ``,``.

Cell kinds
----------
Cells are stripped of surrounding whitespace and classified in this order:

``null``
    empty, ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive).
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive).
``int``
    optional sign followed by digits.
``float``
    a finite decimal number, optionally with an exponent.
``iso_date``
    a valid calendar date written as ``YYYY-MM-DD``.
``string``
    anything else.

Column type
-----------
A column's type is its most common non-null kind, where ``int`` cells count
towards ``float`` when both appear.  Ties go to the more general kind
(``string`` > ``iso_date`` > ``float`` > ``int`` > ``bool``).  A column with no
non-null cells is ``string``.  A ``string`` column accepts every cell, a
``float`` column also accepts ``int`` cells; any other non-null cell is a
type-drift anomaly.  ``min``/``max`` are taken over the accepted cells (ISO
dates and strings compare lexicographically).

Anomalies
---------
``duplicate_headers``
    header names used more than once, with their 1-based positions.
``ragged_rows``
    data rows whose field count differs from the header's.  Missing cells
    count as nulls; extra cells are ignored.
``high_null_columns``
    columns whose null rate is at least ``high_null_threshold``.
``type_drift``
    non-null cells not accepted by their column's type.

The report is a plain dict of JSON-serializable values.  Columns follow
header order and anomaly lists are sorted by line, then column position, so
the same input always yields the same report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "classify_cell", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 8192
# Tie-break order for the dominant kind: later entries are more general.
_KIND_PRECEDENCE = ("bool", "int", "float", "iso_date", "string")


def classify_cell(value: str) -> tuple[str, object]:
    """Return the ``(kind, parsed value)`` pair for one raw cell."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return "null", None
    if lowered in _BOOL_TOKENS:
        return "bool", _BOOL_TOKENS[lowered]
    if _INT_RE.fullmatch(text):
        return "int", int(text)
    if _FLOAT_RE.fullmatch(text):
        return "float", float(text)
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            pass
        else:
            return "iso_date", text
    return "string", text


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        if fields:
            records.append((previous_end + 1, fields))
        previous_end = reader.line_num
    return records


def _dominant_kind(kinds: Counter) -> str:
    counts = Counter(kinds)
    if counts["int"] and counts["float"]:
        counts["float"] += counts.pop("int")
    candidates = [kind for kind in _KIND_PRECEDENCE if counts[kind]]
    if not candidates:
        return "string"
    return max(candidates, key=lambda kind: (counts[kind], _KIND_PRECEDENCE.index(kind)))


def _accepts(column_type: str, kind: str) -> bool:
    return column_type in ("string", kind) or (column_type == "float" and kind == "int")


def _profile_column(name, position, cells, row_count, high_null_threshold):
    """Build one column profile plus its high-null and type-drift anomalies."""
    classified = [(line, raw.strip(), *classify_cell(raw)) for line, raw in cells]
    null_lines = [line for line, _, kind, _ in classified if kind == "null"]
    non_null = [item for item in classified if item[2] != "null"]
    column_type = _dominant_kind(Counter(kind for _, _, kind, _ in non_null))

    accepted = []
    drift = []
    for line, text, kind, parsed in non_null:
        if not _accepts(column_type, kind):
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "position": position,
                    "expected": column_type,
                    "actual": kind,
                    "value": text,
                }
            )
        elif column_type == "string":
            accepted.append(text)
        elif column_type == "float":
            accepted.append(float(parsed))
        else:
            accepted.append(parsed)

    null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
    profile = {
        "name": name,
        "position": position,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({text for _, text, _, _ in non_null}),
        "min": min(accepted) if accepted else None,
        "max": max(accepted) if accepted else None,
        "drift_count": len(drift),
    }
    high_null = None
    if row_count and null_rate >= high_null_threshold:
        high_null = {
            "column": name,
            "position": position,
            "null_rate": null_rate,
            "null_lines": null_lines,
        }
    return profile, high_null, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, header = records[0]
    header = [name.strip() for name in header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]

    width = len(header)
    for line, fields in rows:
        if len(fields) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(fields)})

    drift = []
    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        profile, high_null, column_drift = _profile_column(
            name, index + 1, cells, len(rows), high_null_threshold
        )
        report["columns"].append(profile)
        if high_null is not None:
            anomalies["high_null_columns"].append(high_null)
        drift.extend(column_drift)
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["position"]))
    return report
