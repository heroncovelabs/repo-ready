"""Profile CSV text and detect common data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
delimiter is sniffed from ``,``, ``;``, tab and ``|`` (falling back to ``,``)
unless one is given.  The first non-blank record is the header; blank lines
are skipped.

Every non-null cell is classified as one of ``bool`` (``true``/``false``,
case-insensitive), ``int``, ``float``, ``iso_date`` (``YYYY-MM-DD``) or
``string``.  A column's type is the most common kind among its non-null cells
(ties go to the kind seen first); ``int`` cells are promoted to ``float`` when
the column also holds floats.  Cells that are empty, whitespace-only or one of
:data:`NULL_TOKENS` (case-insensitive) are null, and so are cells missing from
short rows.

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header's.
``duplicate_headers``
    Header names used by more than one column.
``high_null_columns``
    Columns whose null rate exceeds ``null_threshold``.
``type_drift``
    Non-null cells whose kind does not match their column's type.

All line numbers are 1-based physical lines of the record's first line, and
column numbers are 1-based.  The report contains only JSON-serializable
values, columns follow header order and every anomaly list is sorted by line
and column, so identical input always yields an identical report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "classify_value", "profile_csv"]

CANDIDATE_DELIMITERS = ",;\t|"
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the kind of a non-null cell: bool, int, float, iso_date or string."""
    text = value.strip()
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
    if kind == "bool":
        return text.lower() == "true"
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    return text


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:65536], delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def _column_type(kinds: list[str]) -> str:
    if not kinds:
        return "string"
    if "float" in kinds:
        kinds = ["float" if kind == "int" else kind for kind in kinds]
    counts = Counter(kinds)
    return max(counts, key=counts.__getitem__)


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    null_threshold: float,
) -> tuple[dict, dict | None, list[dict]]:
    """Profile one column given ``(line, value)`` cells (``None`` = missing)."""
    null_lines = [line for line, value in cells if value is None or _is_null(value)]
    present = [(line, value.strip()) for line, value in cells if value is not None and not _is_null(value)]
    kinds = [classify_value(value) for _, value in present]
    column_type = _column_type(kinds)

    conforming = []
    drift = []
    for (line, value), kind in zip(present, kinds):
        if kind == column_type or (kind == "int" and column_type == "float"):
            conforming.append(_convert(value, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "column": index + 1,
                    "name": name,
                    "expected": column_type,
                    "actual": kind,
                    "value": value,
                }
            )

    null_rate = round(len(null_lines) / len(cells), 6) if cells else 0.0
    profile = {
        "index": index + 1,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in present}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
    }
    high_null = None
    if null_rate > null_threshold:
        high_null = {"column": index + 1, "name": name, "null_rate": null_rate, "lines": null_lines}
    return profile, high_null, drift


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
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
    anomalies = report["anomalies"]
    report["header"] = header
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index + 1)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "columns": columns}
        for name, columns in positions.items()
        if len(columns) > 1
    ]

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append({"line": line, "expected": len(header), "actual": len(fields)})

    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else None) for line, fields in rows]
        profile, high_null, drift = _profile_column(index, name, cells, null_threshold)
        report["columns"].append(profile)
        if high_null is not None:
            anomalies["high_null_columns"].append(high_null)
        anomalies["type_drift"].extend(drift)

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["column"]))
    return report
