"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank (empty or whitespace-only) lines are skipped
but still counted, while a line of bare delimiters is a row of nulls.  Every
reported line number is the exact 1-based physical line on which the record
starts (a quoted field spanning several lines does not shift later rows).

Dialect
-------
The delimiter is sniffed from ``,``, ``;``, tab and ``|`` and falls back to
``,`` when :class:`csv.Sniffer` cannot decide.  Pass ``delimiter`` to skip
sniffing.

Column profiles
---------------
Cells are stripped of surrounding whitespace.  An empty cell or one of
:data:`NULL_TOKENS` (case-insensitive) is null; cells missing from a short
row are null too, while extra cells in a long row are ignored.  Every other
cell is classified as ``int``, ``float``, ``bool`` (``true``/``false``/
``yes``/``no``), ``iso_date`` (a valid ``YYYY-MM-DD`` date) or ``string``.

A column's type is the single kind of its non-null cells; ``int`` and
``float`` together widen to ``float``; any other mix, or a column with no
non-null cells, is ``string``.  ``min``/``max`` are numbers for numeric
columns, booleans for ``bool``, and strings for ``iso_date`` and ``string``
columns (ISO dates sort chronologically as text).

Anomalies
---------
``duplicate_header``
    A header name already used by an earlier column (on the header line).
``ragged_row``
    A data row whose field count differs from the header's.
``high_null``
    A column whose null rate is at least ``null_threshold`` (``line`` is
    ``None`` because the finding concerns the whole column).
``type_drift``
    In a column with mixed kinds, a cell whose kind is incompatible with the
    column's dominant kind (the most frequent one, ``int`` counting towards
    ``float``; ties go to the kind seen first).

Each anomaly is a dict with ``kind``, ``line``, ``column`` (header name or
``None``) and ``message``.  Column profiles follow header order and
anomalies are sorted by line, column index and kind, so the report is fully
deterministic and JSON-serializable.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

DELIMITERS = ",;\t|"
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOLS = {"true": True, "yes": True, "false": False, "no": False}
_SNIFF_BYTES = 4096


def _classify(value: str) -> str:
    """Return the kind of a non-null, stripped cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOLS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, column_type: str) -> object:
    """Convert a cell to the comparable Python value for ``column_type``."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOLS[value.lower()]
    return value


def _family(kind: str, has_float: bool) -> str:
    """Map ``int`` to ``float`` when the column also holds floats."""
    return "float" if has_float and kind == "int" else kind


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_BYTES], delimiters=DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    end_line = 0
    for fields in reader:
        start_line = end_line + 1
        end_line = reader.line_num
        is_blank = len(fields) <= 1 and not "".join(fields).strip()
        if not is_blank:
            records.append((start_line, fields))
    return records


def _anomaly(kind: str, line: int | None, column: str | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    null_threshold: float,
) -> tuple[dict, list[tuple[int, dict]]]:
    """Profile one column; ``cells`` holds ``(line, value)`` with ``None`` for nulls."""
    values = [(line, value) for line, value in cells if value is not None]
    kinds = [(line, value, _classify(value)) for line, value in values]
    has_float = any(kind == "float" for _, _, kind in kinds)
    families = Counter(_family(kind, has_float) for _, _, kind in kinds)

    anomalies: list[tuple[int, dict]] = []
    if len(families) == 1:
        column_type = next(iter(families))
    else:
        column_type = "string"
        if families:
            # Counter preserves insertion order, so ties go to the first kind seen.
            dominant = max(families, key=families.__getitem__)
            for line, value, kind in kinds:
                found = _family(kind, has_float)
                if found != dominant:
                    message = f"value {value!r} is {found}, column is mostly {dominant}"
                    anomalies.append((index, _anomaly("type_drift", line, name, message)))

    null_count = len(cells) - len(values)
    null_rate = round(null_count / len(cells), 6) if cells else 0.0
    if cells and null_rate >= null_threshold:
        message = f"null rate {null_rate} is at or above threshold {null_threshold}"
        anomalies.append((index, _anomaly("high_null", None, name, message)))

    converted = [_convert(value, column_type) for _, value in values]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "count": len(values),
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in values}),
        "min": min(converted) if converted else None,
        "max": max(converted) if converted else None,
    }
    return profile, anomalies


def _sort_key(item: tuple[int, dict]) -> tuple:
    index, anomaly = item
    line = anomaly["line"]
    return (line is None, line or 0, index, anomaly["kind"])


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect`` (``{"delimiter": ...}``), ``header``,
    ``row_count``, ``columns`` (one profile per header column, in order) and
    ``anomalies``.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies: list[tuple[int, dict]] = []

    seen: set[str] = set()
    for index, name in enumerate(header):
        if name in seen:
            message = f"header {name!r} repeats an earlier column (column {index + 1})"
            anomalies.append((index, _anomaly("duplicate_header", header_line, name, message)))
        seen.add(name)

    width = len(header)
    for line, fields in rows:
        if len(fields) != width:
            message = f"expected {width} fields, found {len(fields)}"
            anomalies.append((-1, _anomaly("ragged_row", line, None, message)))

    columns = []
    for index, name in enumerate(header):
        cells = []
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else ""
            cells.append((line, None if value.lower() in NULL_TOKENS else value))
        profile, column_anomalies = _profile_column(index, name, cells, null_threshold)
        columns.append(profile)
        anomalies.extend(column_anomalies)

    report["header"] = header
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = [anomaly for _, anomaly in sorted(anomalies, key=_sort_key)]
    return report
