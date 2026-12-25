"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module only.  The delimiter is sniffed from ``, ; <tab> |`` unless given
explicitly, falling back to a comma.  The first non-blank record is the
header; blank lines are ignored everywhere.

Cell types
----------
A cell is *null* when its stripped value is empty or one of
:data:`NULL_TOKENS` (case-insensitive).  Other cells are classified, in this
order, as ``int``, ``float``, ``bool`` (``true``/``false``, any case),
``iso_date`` (``YYYY-MM-DD`` naming a real calendar day) or ``string``.

A column's type is the single type of its non-null cells, with ``int`` and
``float`` together widening to ``float``.  Any other mix, or a column with
no non-null cells, is ``string``.  ``min``/``max`` are numbers for numeric
columns, booleans for ``bool`` columns and strings otherwise (ISO dates sort
chronologically as strings); both are ``None`` when the column is all null.
Cells missing from short rows count as null; extra cells are ignored.

Anomalies
---------
``duplicate_headers``
    Header names (compared after stripping) used by more than one column.
``ragged_rows``
    Records whose cell count differs from the header's.
``high_null_columns``
    Columns whose null rate is strictly above ``null_threshold``.
``type_drift``
    In a column mixing incompatible types, every cell whose type differs
    from the majority type (``int`` and ``float`` are compatible; ties go to
    the earlier type in :data:`TYPES`).

Every line number is the 1-based physical line on which the record starts,
so quoted multi-line cells do not shift later rows.  Column positions are
1-based.  The report contains only dicts, lists, strings, numbers, booleans
and ``None``; columns keep header order and each anomaly list is sorted by
line (or position), so the output is fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _cell_type(value):
    """Return the type name of a stripped, non-null cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _family(cell_type):
    return "numeric" if cell_type in ("int", "float") else cell_type


def _sniff_delimiter(text):
    try:
        dialect = csv.Sniffer().sniff(
            text[:_SNIFF_SAMPLE_CHARS], delimiters=_CANDIDATE_DELIMITERS
        )
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text, delimiter):
    """Yield ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    end_line = 0
    for cells in reader:
        start_line = end_line + 1
        end_line = reader.line_num
        if cells:
            yield start_line, cells


def _bounds(column_type, values):
    if not values:
        return None, None
    if column_type == "int":
        parsed = [int(value) for value in values]
    elif column_type == "float":
        parsed = [float(value) for value in values]
    elif column_type == "bool":
        parsed = [value.lower() == "true" for value in values]
    else:
        parsed = values
    return min(parsed), max(parsed)


def _profile_column(position, name, cells, row_count, null_threshold):
    """Return ``(column_profile, high_null_or_None, drift_list)``.

    ``cells`` is a list of ``(line, stripped_value_or_None)`` pairs, one per
    data row, where ``None`` marks a null or missing cell.
    """
    typed = [(line, value, _cell_type(value)) for line, value in cells if value is not None]
    null_lines = [line for line, value in cells if value is None]
    present_types = {cell_type for _, _, cell_type in typed}
    families = Counter(_family(cell_type) for _, _, cell_type in typed)

    drift = []
    if len(families) == 1:
        column_type = present_types.pop() if len(present_types) == 1 else "float"
    else:
        column_type = "string"
        if families:
            family_order = [_family(cell_type) for cell_type in TYPES]
            majority = min(
                families, key=lambda family: (-families[family], family_order.index(family))
            )
            numeric_types = {t for t in present_types if _family(t) == "numeric"}
            if majority == "numeric":
                expected = "int" if numeric_types == {"int"} else "float"
            else:
                expected = majority
            drift = [
                {
                    "column": name,
                    "position": position,
                    "line": line,
                    "value": value,
                    "expected": expected,
                    "actual": cell_type,
                }
                for line, value, cell_type in typed
                if _family(cell_type) != majority
            ]

    values = [value for _, value, _ in typed]
    minimum, maximum = _bounds(column_type, values)
    null_rate = len(null_lines) / row_count if row_count else 0.0
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len(set(values)),
        "min": minimum,
        "max": maximum,
    }
    high_null = None
    if null_rate > null_threshold:
        high_null = {
            "column": name,
            "position": position,
            "null_rate": null_rate,
            "lines": null_lines,
        }
    return profile, high_null, drift


def profile_csv(text, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report dict.

    ``delimiter`` overrides sniffing.  ``null_threshold`` is the null rate a
    column must exceed to be reported in ``high_null_columns``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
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

    positions_by_name = {}
    for position, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "positions": positions}
        for name, positions in sorted(positions_by_name.items(), key=lambda item: item[1][0])
        if len(positions) > 1
    ]

    for line, cells in rows:
        if len(cells) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(cells)}
            )

    for index, name in enumerate(header):
        cells = []
        for line, row in rows:
            value = row[index].strip() if index < len(row) else ""
            cells.append((line, None if value.lower() in NULL_TOKENS else value))
        profile, high_null, drift = _profile_column(
            index + 1, name, cells, len(rows), null_threshold
        )
        report["columns"].append(profile)
        if high_null is not None:
            anomalies["high_null_columns"].append(high_null)
        anomalies["type_drift"].extend(drift)

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["position"]))
    return report
