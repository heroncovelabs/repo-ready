"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  The first non-blank record is the header;
every following non-blank record is a data row.  Blank lines are skipped but
still counted, so every reported ``line`` is the exact 1-based physical line on
which the record starts (a quoted field may span several lines).

Dialect
-------
Unless ``delimiter`` is given, it is sniffed from the first lines with
:class:`csv.Sniffer`, restricted to ``,``, ``;``, tab and ``|``.  When sniffing
fails the delimiter falls back to ``,``.

Cell typing
-----------
Cells are stripped of surrounding whitespace.  A cell is *null* when it is
empty or one of ``na``, ``n/a``, ``null``, ``none`` (case-insensitive).
Otherwise its kind is the first that matches:

``int``       optional sign followed by digits, e.g. ``-42``
``float``     decimal or exponent notation, e.g. ``3.5``, ``.5``, ``1e3``
``bool``      ``true`` or ``false`` (case-insensitive)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Column profiles
---------------
A column's ``type`` is its most common kind, where ``int`` cells count as
``float`` once the column holds any float cell.  Ties go to the more general
kind (``string`` > ``iso_date`` > ``bool`` > ``float`` > ``int``); a column
without non-null cells is typed ``string``.  ``null_rate`` is the share of
data rows whose cell is null (missing cells of short rows count as null) and
``distinct_count`` counts distinct non-null cells as written.  ``min`` and
``max`` are taken over cells compatible with the column type, compared as
numbers, booleans, dates or strings; dates are reported as ISO strings.  Both
are ``None`` when the column has no compatible cell.  Cells beyond the header
width are ignored.

Anomalies
---------
``ragged_rows``        rows whose field count differs from the header's
``duplicate_headers``  header names used by more than one column
``high_null_columns``  columns whose ``null_rate`` is at least
                       ``null_threshold`` (only when there are data rows)
``type_drift``         non-null cells incompatible with the column type
                       (any cell is compatible with ``string``; ``int`` is
                       compatible with ``float``)

Columns are listed in header order, anomalies by line and then column, so the
same input always produces the same report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["KINDS", "NULL_TOKENS", "infer_kind", "profile_csv"]

KINDS = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_LINES = 20
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def infer_kind(value: str) -> str | None:
    """Return the kind of a single cell, or ``None`` when it is null."""
    cell = value.strip()
    if cell.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(cell):
        return "int"
    if _FLOAT_RE.fullmatch(cell):
        return "float"
    if cell.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(cell):
        try:
            date.fromisoformat(cell)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:_SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _column_type(kinds: Counter) -> str:
    if not kinds:
        return "string"
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(counts, key=lambda kind: (counts[kind], KINDS.index(kind)))


def _is_compatible(kind: str, column_type: str) -> bool:
    return column_type == "string" or kind == column_type or (kind, column_type) == ("int", "float")


def _convert(cell: str, column_type: str) -> object:
    if column_type == "int":
        return int(cell)
    if column_type == "float":
        return float(cell)
    if column_type == "bool":
        return cell.lower() == "true"
    return cell


def _profile_column(index: int, name: str, cells: list[tuple[int, str]], row_count: int) -> tuple[dict, list[dict]]:
    typed = [(line, cell, infer_kind(cell)) for line, cell in cells]
    non_null = [(line, cell, kind) for line, cell, kind in typed if kind is not None]
    column_type = _column_type(Counter(kind for _, _, kind in non_null))
    null_count = row_count - len(non_null)

    values = []
    drift = []
    for line, cell, kind in non_null:
        if _is_compatible(kind, column_type):
            values.append(_convert(cell, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "column": index,
                    "name": name,
                    "expected": column_type,
                    "actual": kind,
                    "value": cell,
                }
            )

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "non_null_count": len(non_null),
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({cell for _, cell, _ in non_null}),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }
    return profile, drift


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with their 1-based starting line."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    consumed = 0
    for row in reader:
        start = consumed + 1
        consumed = reader.line_num
        if row and any(field.strip() for field in row):
            records.append((start, row))
    return records


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter},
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
    if not records:
        return report

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "columns": indexes, "line": header_line}
        for name, indexes in sorted(positions.items(), key=lambda item: item[1][0])
        if len(indexes) > 1
    ]

    anomalies["ragged_rows"] = [
        {"line": line, "expected": len(names), "actual": len(row)} for line, row in rows if len(row) != len(names)
    ]

    drift = []
    for index, name in enumerate(names):
        cells = [(line, row[index].strip()) for line, row in rows if index < len(row)]
        profile, column_drift = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] >= null_threshold:
            anomalies["high_null_columns"].append(
                {"column": index, "name": name, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["column"]))
    return report
