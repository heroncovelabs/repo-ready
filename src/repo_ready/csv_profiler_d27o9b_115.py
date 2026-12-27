"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank lines are skipped but still count towards line numbers, and a
record spanning several physical lines (quoted newlines) is reported at the
line where it starts.  All line numbers are 1-based.

Dialect
-------
Unless ``delimiter`` is given, it is chosen from ``,``, tab, ``;`` and ``|``
as the candidate that splits the first non-blank line into the most fields;
ties go to the earlier candidate.

Column schema
-------------
Cells are stripped of surrounding whitespace.  A cell whose lower-cased value
is in ``null_tokens`` is null; a cell missing from a short row is null too.
Each non-null cell is classified as ``int``, ``float``, ``bool``
(``true``/``false``/``yes``/``no``), ``iso_date`` (a valid ``YYYY-MM-DD``) or
``string``.  The column type is the most common classification, counting
``int`` cells as ``float`` when the column holds any ``float`` cell; ties go
to the earlier type in :data:`TYPE_ORDER` and a column without values is
``string``.  ``min`` and ``max`` cover the cells that conform to the column
type: numbers are compared numerically, dates chronologically, booleans as
``false < true`` and strings lexicographically.  ``distinct_count`` counts
distinct non-null cell texts.

Anomalies
---------
``duplicate_header``
    A header name repeats an earlier one; reported at each repeat.
``ragged_row``
    A data row has a different number of fields than the header.  Extra
    fields are ignored.
``high_null_column``
    A column's null rate exceeds ``high_null_threshold``; reported at the
    header line.
``type_drift``
    A non-null cell does not conform to its column type.  ``int`` cells
    conform to ``float`` columns and every cell conforms to ``string``.

Anomalies are sorted by line, column position and kind.  Reports contain only
dicts, lists, strings, numbers, booleans and ``None``, so they serialise with
:func:`json.dumps`, and the same input always yields the same report.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
DELIMITER_CANDIDATES = (",", "\t", ";", "|")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_BOOL_VALUES = {"true": True, "false": False, "yes": True, "no": False}
_INT_RE = re.compile(r"[+-]?\d+", re.ASCII)
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_KIND_ORDER = ("duplicate_header", "high_null_column", "ragged_row", "type_drift")


def classify_value(value):
    """Return ``(type, parsed_value)`` for a stripped, non-null cell."""
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        number = float(value)
        if not math.isinf(number):
            return "float", number
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
        return "bool", _BOOL_VALUES[lowered]
    if _DATE_RE.fullmatch(value):
        try:
            return "iso_date", date.fromisoformat(value)
        except ValueError:
            pass
    return "string", value


def detect_delimiter(text):
    """Pick the candidate delimiter that splits the first non-blank line most."""
    first = next((line for line in text.splitlines() if line.strip()), "")

    def score(candidate):
        fields = next(csv.reader([first], delimiter=candidate), [])
        return len(fields), -DELIMITER_CANDIDATES.index(candidate)

    return max(DELIMITER_CANDIDATES, key=score)


def profile_csv(
    text,
    *,
    delimiter=None,
    null_tokens=DEFAULT_NULL_TOKENS,
    high_null_threshold=DEFAULT_HIGH_NULL_THRESHOLD,
):
    """Profile CSV ``text`` and return a JSON-serialisable report dict."""
    if delimiter is None:
        delimiter = detect_delimiter(text)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _read_records(text, delimiter)
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    nulls = {token.lower() for token in null_tokens}
    anomalies = _duplicate_headers(header_line, names)

    cells = [[] for _ in names]
    for line, row in rows:
        if len(row) != len(names):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "expected_fields": len(names),
                    "actual_fields": len(row),
                    "message": f"row has {len(row)} fields, expected {len(names)}",
                }
            )
        for index, column_cells in enumerate(cells):
            value = row[index].strip() if index < len(row) else ""
            column_cells.append((line, None if value.lower() in nulls else value))

    for index, name in enumerate(names):
        column, column_anomalies = _profile_column(
            index + 1, name, cells[index], header_line, high_null_threshold
        )
        report["columns"].append(column)
        anomalies.extend(column_anomalies)

    anomalies.sort(
        key=lambda a: (a["line"], a["column"] or 0, _KIND_ORDER.index(a["kind"]))
    )
    report.update(header_line=header_line, row_count=len(rows), anomalies=anomalies)
    return report


def _read_records(text, delimiter):
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def _duplicate_headers(header_line, names):
    anomalies = []
    first_seen = {}
    for position, name in enumerate(names, start=1):
        if name in first_seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": position,
                    "name": name,
                    "first_column": first_seen[name],
                    "message": f"header {name!r} duplicates column {first_seen[name]}",
                }
            )
        else:
            first_seen[name] = position
    return anomalies


def _column_type(type_counts):
    counts = dict(type_counts)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    best = max(TYPE_ORDER, key=lambda t: (counts.get(t, 0), -TYPE_ORDER.index(t)))
    return best if counts.get(best) else "string"


def _conforms(value_type, column_type):
    return (
        value_type == column_type
        or column_type == "string"
        or (value_type == "int" and column_type == "float")
    )


def _bound_value(column_type, raw, parsed):
    if column_type == "string":
        return raw
    if column_type == "float":
        return float(parsed)
    if column_type == "iso_date":
        return parsed.isoformat()
    return parsed


def _profile_column(position, name, cells, header_line, high_null_threshold):
    classified = [
        (line, value, *classify_value(value))
        for line, value in cells
        if value is not None
    ]
    type_counts = Counter(value_type for _, _, value_type, _ in classified)
    column_type = _column_type(type_counts)

    anomalies = []
    conforming = []
    for line, raw, value_type, parsed in classified:
        if _conforms(value_type, column_type):
            conforming.append(_bound_value(column_type, raw, parsed))
        else:
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": position,
                    "name": name,
                    "value": raw,
                    "expected_type": column_type,
                    "actual_type": value_type,
                    "message": f"{name!r} value {raw!r} is {value_type}, "
                    f"expected {column_type}",
                }
            )

    row_count = len(cells)
    null_count = row_count - len(classified)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    if row_count and null_rate > high_null_threshold:
        anomalies.append(
            {
                "kind": "high_null_column",
                "line": header_line,
                "column": position,
                "name": name,
                "null_rate": null_rate,
                "message": f"{name!r} null rate {null_rate} exceeds "
                f"{high_null_threshold}",
            }
        )

    column = {
        "position": position,
        "name": name,
        "type": column_type,
        "type_counts": {t: type_counts.get(t, 0) for t in TYPE_ORDER},
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({raw for _, raw, _, _ in classified}),
        "min": min(conforming, default=None),
        "max": max(conforming, default=None),
    }
    return column, anomalies
