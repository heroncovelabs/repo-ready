"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first non-blank record is the header; every later non-blank record is a
data row.  Cells are compared after stripping surrounding whitespace.

Dialect
-------
The delimiter is sniffed with :class:`csv.Sniffer` among ``,``, ``;``, tab
and ``|``, falling back to ``,`` when sniffing fails.  The quote character is
always ``"``.  A leading UTF-8 byte order mark is ignored.

Schema
------
A cell is null when it is empty or one of ``NULL_TOKENS`` (case-insensitive).
Non-null cells are classified, in this order, as ``bool`` (``true``,
``false``, ``yes``, ``no``), ``int``, ``float`` (finite decimal or exponent
notation), ``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or
``string``.  Each column's ``inferred_type`` is its most common cell type,
with ``int`` cells counted as ``float`` when both occur; ties go to the
earlier type in ``TYPES``.  A column with no non-null cells is ``string``.

``min`` and ``max`` cover the cells matching the inferred type: numbers for
``int``/``float``, ISO strings for ``iso_date``, ``False``/``True`` for
``bool`` and lexicographic order for ``string`` (all non-null cells).  Cells
missing from short rows count as nulls; extra cells in long rows are ignored.

Anomalies
---------
Each anomaly is a dict with ``kind``, 1-based physical ``line``, 1-based
``column`` (``None`` for whole-row issues) and ``message``.  For records that
span several physical lines, ``line`` is the line the record starts on.

``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name that repeats an earlier one; points at the repeat.
``high_null``
    A column whose null rate is at least ``null_threshold``; points at the
    header line.
``type_drift``
    A non-null cell whose type does not match its column's inferred type.

Anomalies are sorted by line, column and kind; columns keep header order.
Only the Python standard library is used and the report is JSON-serializable.
"""

import codecs
import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_BOM = codecs.BOM_UTF8.decode("utf-8")


def _classify(value: str) -> str:
    """Return the type name of a stripped, non-null cell value."""
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, type_name: str):
    """Return ``value`` as the comparable, JSON-friendly form of ``type_name``."""
    if type_name == "int":
        return int(value)
    if type_name == "float":
        return float(value)
    if type_name == "bool":
        return _BOOL_VALUES[value.lower()]
    return value


def _compatible(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _infer_type(type_counts: Counter) -> str:
    counts = Counter(type_counts)
    if counts["int"] and counts["float"]:
        counts["float"] += counts.pop("int")
    best = "string"
    best_count = 0
    for type_name in TYPES:
        if counts[type_name] > best_count:
            best, best_count = type_name, counts[type_name]
    return best


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def _anomaly(kind: str, line: int, column: int | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def _profile_column(index: int, name: str, cells: list[tuple[int, str]], row_count: int) -> tuple[dict, list[dict]]:
    """Profile one column from its ``(line, stripped_value)`` cells."""
    non_null = [(line, value) for line, value in cells if value.lower() not in NULL_TOKENS]
    typed = [(line, value, _classify(value)) for line, value in non_null]
    type_counts = Counter(cell_type for _, _, cell_type in typed)
    inferred = _infer_type(type_counts)

    matching = [_convert(value, inferred) for _, value, cell_type in typed if _compatible(cell_type, inferred)]
    if inferred == "string":
        matching = [value for _, value in non_null]
    null_count = row_count - len(non_null)
    profile = {
        "index": index,
        "name": name,
        "inferred_type": inferred,
        "type_counts": {type_name: type_counts[type_name] for type_name in TYPES if type_counts[type_name]},
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value in non_null}),
        "min": min(matching) if matching else None,
        "max": max(matching) if matching else None,
    }

    drift = [
        _anomaly(
            "type_drift",
            line,
            index,
            f"column {name!r} expected {inferred}, got {cell_type} value {value!r}",
        )
        for line, value, cell_type in typed
        if not _compatible(cell_type, inferred)
    ]
    return profile, drift


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and detect data-quality anomalies.

    Args:
        text: The CSV document.
        delimiter: Field delimiter; sniffed from ``text`` when ``None``.
        null_threshold: Null rate at or above which a column is reported as
            ``high_null``.  Must be between ``0`` and ``1``.

    Returns:
        A dict with ``dialect`` (``delimiter`` and ``quotechar``), ``header``
        (stripped names), ``row_count``, ``columns`` (profiles in header
        order) and ``anomalies`` (sorted as described in the module
        docstring).
    """
    if not 0 <= null_threshold <= 1:
        raise ValueError(f"null_threshold must be between 0 and 1, got {null_threshold}")
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    (header_line, raw_header), rows = records[0], records[1:]
    header = [name.strip() for name in raw_header]
    anomalies = []

    seen = set()
    for index, name in enumerate(header, start=1):
        if name in seen:
            anomalies.append(_anomaly("duplicate_header", header_line, index, f"duplicate header name {name!r}"))
        seen.add(name)

    for line, row in rows:
        if len(row) != len(header):
            message = f"expected {len(header)} fields, got {len(row)}"
            anomalies.append(_anomaly("ragged_row", line, None, message))

    columns = []
    for position, name in enumerate(header):
        cells = [(line, row[position].strip()) for line, row in rows if position < len(row)]
        profile, drift = _profile_column(position + 1, name, cells, len(rows))
        columns.append(profile)
        anomalies.extend(drift)
        if rows and profile["null_rate"] >= null_threshold:
            message = f"column {name!r} null rate {profile['null_rate']} >= {null_threshold}"
            anomalies.append(_anomaly("high_null", header_line, position + 1, message))

    anomalies.sort(key=lambda item: (item["line"], item["column"] or 0, item["kind"]))
    report.update(header=header, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
