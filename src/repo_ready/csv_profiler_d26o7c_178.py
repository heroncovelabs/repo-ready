"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; blank lines are skipped but still count towards line numbers.

Dialect
-------
Unless given explicitly, the delimiter is the candidate (``,``, ``\\t``,
``;``, ``|``) that occurs most often in the header line; ties go to the
earlier candidate and a header without any candidate uses ``,``.

Column profile
--------------
Each non-null cell is classified as ``int``, ``float``, ``bool``
(``true``/``false``, case-insensitive), ``iso_date`` (``YYYY-MM-DD``) or
``string``.  A cell is null when it is empty or one of ``NA``, ``N/A``,
``NULL``, ``None`` (case-insensitive, surrounding whitespace ignored); cells
missing from short rows are null too.  The column type is the most common
cell type, with ``int`` cells counted as ``float`` when the column also holds
floats; ties go to the earlier type in :data:`TYPES` and an all-null column
is ``string``.  ``min``/``max`` cover the cells matching the column type and
``distinct_count`` counts distinct non-null values.

Anomalies
---------
``ragged_rows``
    Records whose field count differs from the header's.
``duplicate_headers``
    Header names used by more than one column.
``high_null_columns``
    Columns whose null rate is at least ``high_null_threshold``.
``type_drift``
    Non-null cells whose type does not match the column type.

All line numbers are 1-based physical lines where the record starts, so
quoted fields spanning lines are handled exactly.  Columns are listed in
header order and every anomaly list is sorted, so the report is deterministic.
"""

import csv
import io
import re
from datetime import date

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
DELIMITER_CANDIDATES = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _classify(value: str) -> str:
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in ("true", "false"):
        return "bool"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, column_type: str):
    text = value.strip()
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _matches(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type, column_type) == ("int", "float")


def _column_type(cell_types: list) -> str:
    counts = {name: cell_types.count(name) for name in TYPES}
    if counts["float"]:
        counts["float"] += counts.pop("int")
    if not any(counts.values()):
        return "string"
    return max(counts, key=lambda name: (counts[name], -TYPES.index(name)))


def _detect_delimiter(header_line: str) -> str:
    best = max(DELIMITER_CANDIDATES, key=lambda d: (header_line.count(d), -DELIMITER_CANDIDATES.index(d)))
    return best if header_line.count(best) else ","


def _read_records(text: str, delimiter: str) -> list:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for fields in reader:
        if fields:
            records.append((next_line, fields))
        next_line = reader.line_num + 1
    return records


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        first_line = next((line for line in text.splitlines() if line.strip()), "")
        delimiter = _detect_delimiter(first_line)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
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
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions_by_name = {}
    for position, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(position)
    for name, positions in positions_by_name.items():
        if len(positions) > 1:
            anomalies["duplicate_headers"].append({"name": name, "line": header_line, "positions": positions})

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append({"line": line, "expected": len(header), "actual": len(fields)})

    for position, name in enumerate(header, start=1):
        cells = [(line, fields[position - 1]) for line, fields in rows if position <= len(fields)]
        values = [(line, value, _classify(value)) for line, value in cells if not _is_null(value)]
        column_type = _column_type([cell_type for _, _, cell_type in values])
        null_count = len(rows) - len(values)
        null_rate = round(null_count / len(rows), 4) if rows else 0.0
        typed = [_convert(value, column_type) for _, value, cell_type in values if _matches(cell_type, column_type)]
        report["columns"].append(
            {
                "position": position,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value.strip() for _, value, _ in values}),
                "min": min(typed) if typed else None,
                "max": max(typed) if typed else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append({"position": position, "name": name, "null_rate": null_rate})
        for line, value, cell_type in values:
            if not _matches(cell_type, column_type):
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "position": position,
                        "name": name,
                        "expected": column_type,
                        "actual": cell_type,
                        "value": value,
                    }
                )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["position"]))
    return report
