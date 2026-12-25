"""Profile CSV text and flag data-quality anomalies deterministically.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module, treats the first non-blank record as the header and returns a
JSON-serializable report.

Dialect
-------
Unless a delimiter is given, it is sniffed from the first lines with
:class:`csv.Sniffer`, restricted to ``CANDIDATE_DELIMITERS``; when sniffing
fails the delimiter falls back to ``","``.

Type inference
--------------
Cells are stripped of surrounding whitespace.  A cell whose lower-cased value
is in ``NULL_TOKENS`` is null.  Every other cell is classified as ``bool``
(``true``/``false``, any case), ``int``, ``float``, ``iso_date``
(``YYYY-MM-DD`` naming a real calendar date) or ``string``.  A column whose
non-null values are a mix of ``int`` and ``float`` is a ``float`` column.  The
column type is the most frequent kind; ties, and columns without any
non-null value, resolve to ``string``.  ``min``/``max`` are taken over the
values matching the column type (numbers for ``int``/``float``, booleans for
``bool``, ISO strings for ``iso_date``, plain strings for ``string``).

Anomalies
---------
Line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at its first line.

* ``duplicate_header`` -- a header name used by more than one column.
* ``ragged_row`` -- a data row whose cell count differs from the header.
  Missing cells count as null; extra cells are ignored.
* ``high_null`` -- a column whose null rate is at least ``null_threshold``.
* ``type_drift`` -- a non-null cell whose kind does not match its column type.

Anomalies are listed in that kind order; within a kind they are ordered by
line and then column index.  Columns are always in header order.
"""

import csv
import io
import re
from datetime import date

__all__ = [
    "CANDIDATE_DELIMITERS",
    "DEFAULT_NULL_THRESHOLD",
    "NULL_TOKENS",
    "profile_csv",
]

CANDIDATE_DELIMITERS = ",;\t|"
DEFAULT_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

_SNIFF_LINES = 20
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _sniff_delimiter(text):
    sample = "\n".join(text.splitlines()[:_SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _is_null(value):
    return value.lower() in NULL_TOKENS


def _classify(value):
    if value.lower() in ("true", "false"):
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


def _convert(value, column_type):
    if column_type == "bool":
        return value.lower() == "true"
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value) if "." in value or "e" in value.lower() else int(value)
    return value


def _matches(kind, column_type):
    return kind == column_type or (kind == "int" and column_type == "float")


def _column_type(kinds):
    counts = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    best = max(counts.values())
    leaders = sorted(kind for kind, count in counts.items() if count == best)
    return leaders[0] if len(leaders) == 1 else "string"


def _read_records(text, delimiter):
    """Yield ``(first_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous_end = 0
    for cells in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if cells:
            yield start, cells


def profile_csv(text, *, delimiter=None, null_threshold=DEFAULT_NULL_THRESHOLD):
    """Return a profile report for CSV ``text``.

    ``delimiter`` overrides sniffing.  ``null_threshold`` (0..1) is the null
    rate at or above which a column is reported as ``high_null``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError("delimiter must be a single character")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise TypeError("null_threshold must be a number")
    if not 0 <= null_threshold <= 1:
        raise ValueError("null_threshold must be between 0 and 1")

    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    width = len(header)
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    anomalies = report["anomalies"]

    positions = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in sorted(positions.items(), key=lambda item: item[1][0]):
        if len(indexes) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "name": name, "columns": indexes}
            )

    # cells[index] holds (line, stripped value or None for null) per row.
    cells = [[] for _ in range(width)]
    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            cells[index].append((line, None if _is_null(value) else value))

    drift = []
    for index, name in enumerate(header):
        present = [(line, value, _classify(value)) for line, value in cells[index] if value is not None]
        column_type = _column_type(kind for _, _, kind in present)
        null_count = len(rows) - len(present)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        typed = [_convert(value, column_type) for _, value, kind in present if _matches(kind, column_type)]
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(typed) if typed else None,
                "max": max(typed) if typed else None,
            }
        )
        if rows and null_rate >= null_threshold:
            anomalies.append(
                {"kind": "high_null", "column": name, "index": index, "null_rate": null_rate}
            )
        for line, value, kind in present:
            if not _matches(kind, column_type):
                drift.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )
    drift.sort(key=lambda item: (item["line"], item["index"]))
    anomalies.extend(drift)
    return report
