"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  The first non-blank record is the
header; blank records are ignored everywhere else.

Dialect
-------
Unless ``delimiter`` is given, :class:`csv.Sniffer` picks one of ``,``,
``;``, tab or ``|`` from the text; if sniffing fails ``,`` is used.

Schema
------
Every cell is stripped and classified as ``null`` (empty or one of
:data:`NULL_TOKENS`, case-insensitive), ``bool`` (``true``/``false``),
``int``, ``float``, ``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or
``string``.  A column's type is the most frequent non-null cell type, with
``int`` cells counted as ``float`` when the column holds any float.  Ties
are broken by :data:`TYPES` order and an all-null column is ``string``.
``min``/``max`` are computed over the cells matching the column type
(numbers for ``int``/``float``, booleans for ``bool``, strings otherwise).
Missing trailing cells of short rows count as nulls; extra cells are ignored.

Anomalies
---------
``ragged_rows``
    Records whose field count differs from the header's.
``duplicate_headers``
    Header names (after stripping) used by more than one column.
``high_null_columns``
    Columns whose null rate is strictly above ``null_threshold``.
``type_drift``
    Non-null cells whose type does not match their column's type.

All line numbers are 1-based physical lines where the record starts, so
quoted fields spanning several lines are handled.  Columns appear in header
order and every anomaly list is sorted by line, then column position.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_CANDIDATE_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify(value: str) -> str:
    """Return the cell type of ``value``: ``null`` or one of :data:`TYPES`."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return "null"
    if text.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(text: str, kind: str) -> object:
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.lower() == "true"
    return text


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:8192], delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if any(field.strip() for field in fields):
            records.append((start, fields))
    return records


def _column_type(kinds: Counter) -> str:
    if not kinds:
        return "string"
    if "float" in kinds:
        kinds = kinds.copy()
        kinds["float"] += kinds.pop("int", 0)
    return max(TYPES, key=lambda kind: (kinds[kind], -TYPES.index(kind)))


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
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
    rows = records[1:]
    names = [name.strip() for name in header]
    width = len(names)
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    for name, count in Counter(names).items():
        if count > 1:
            positions = [index + 1 for index, other in enumerate(names) if other == name]
            anomalies["duplicate_headers"].append(
                {"line": header_line, "name": name, "positions": positions}
            )
    anomalies["duplicate_headers"].sort(key=lambda item: item["positions"][0])

    for line, fields in rows:
        if len(fields) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected_fields": width, "actual_fields": len(fields)}
            )

    for index, name in enumerate(names):
        cells = [
            (line, fields[index].strip() if index < len(fields) else "") for line, fields in rows
        ]
        typed = [(line, value, classify(value)) for line, value in cells]
        null_lines = [line for line, _, kind in typed if kind == "null"]
        present = [(line, value, kind) for line, value, kind in typed if kind != "null"]
        column_type = _column_type(Counter(kind for _, _, kind in present))
        values = [_convert(value, column_type) for _, value, kind in present if _matches(kind, column_type)]
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0

        report["columns"].append(
            {
                "position": index + 1,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        )
        if null_rate > null_threshold:
            anomalies["high_null_columns"].append(
                {"position": index + 1, "name": name, "null_rate": null_rate, "lines": null_lines}
            )
        for line, value, kind in present:
            if not _matches(kind, column_type):
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "position": index + 1,
                        "name": name,
                        "value": value,
                        "expected": column_type,
                        "actual": kind,
                    }
                )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["position"]))
    return report
