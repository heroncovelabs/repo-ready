"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still count towards line
numbers, and a record spanning several physical lines (a quoted newline) is
reported at the line where it starts.  All line numbers are 1-based.

Dialect
-------
Unless ``delimiter`` is given, the delimiter and quote character are sniffed
from the start of the text among ``,``, ``;``, tab and ``|``; when sniffing
fails the default ``,`` and ``"`` are used.

Cell values
-----------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive);
missing cells of short rows are null too.  A non-null cell is classified as

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     a finite decimal or exponent number
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Column profile
--------------
A column's type is its most frequent value kind, where ``int`` values count
as ``float`` once the column holds any float.  Ties go to the more general
kind (``string`` > ``iso_date`` > ``bool`` > ``float`` > ``int``) and a
column without values is ``string``.  ``min``/``max`` are taken over values
matching the column type: numbers for ``int``/``float``, booleans for
``bool``, ISO strings for ``iso_date`` and lexical order for ``string``.
``distinct_count`` counts distinct non-null values and ``null_rate`` is the
share of null cells, rounded to six decimals.

Anomalies
---------
``ragged_row``
    A data row whose cell count differs from the header's.
``duplicate_header``
    A header name already used by an earlier column (reported at the header
    line for the repeated column).
``high_null``
    A column whose ``null_rate`` exceeds ``high_null_threshold``; reported at
    the header line, with the lines of the null cells in ``null_lines``.
``type_drift``
    A non-null cell whose kind does not fit a non-``string`` column type.

Anomalies are sorted by line, column index (row-level anomalies first) and
kind.  The report holds only dicts, lists, strings, numbers, booleans and
``None``, so it is JSON-serializable, and it is fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
# Ordered from most specific to most general; the order breaks type ties.
TYPES = ("int", "float", "bool", "iso_date", "string")

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 4096
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value):
    """Return the kind of a raw cell value, or ``None`` when it is null."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_dialect(text):
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return dialect.delimiter, dialect.quotechar or '"'


def _read_records(text, delimiter, quotechar):
    """Yield ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, quotechar=quotechar)
    previous_end = 0
    for cells in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if not cells or (len(cells) == 1 and not cells[0].strip()):
            continue
        yield start_line, cells


def _column_type(kind_counts):
    counts = dict(kind_counts)
    if counts.get("float") and counts.get("int"):
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(counts, key=lambda kind: (counts[kind], TYPES.index(kind)))


def _fits(kind, column_type):
    return column_type == "string" or kind == column_type or (kind, column_type) == ("int", "float")


def _typed_value(text, column_type):
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _profile_column(index, name, cells, row_count):
    """Profile one column given its ``(line, raw_cell_or_None)`` pairs."""
    values = []
    null_lines = []
    kind_counts = {}
    for line, raw in cells:
        kind = None if raw is None else classify_value(raw)
        if kind is None:
            null_lines.append(line)
            continue
        values.append((line, raw.strip(), kind))
        kind_counts[kind] = kind_counts.get(kind, 0) + 1

    column_type = _column_type(kind_counts)
    typed = [_typed_value(text, column_type) for _, text, kind in values if _fits(kind, column_type)]
    drift = [
        {"line": line, "value": text, "expected": column_type, "found": kind}
        for line, text, kind in values
        if not _fits(kind, column_type)
    ]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / row_count, 6) if row_count else 0.0,
        "distinct_count": len({text for _, text, _ in values}),
        "min": min(typed) if typed else None,
        "max": max(typed) if typed else None,
    }
    return profile, null_lines, drift


def profile_csv(text, *, delimiter=None, high_null_threshold=0.5):
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The report has ``dialect`` (``delimiter`` and ``quotechar``), ``header``,
    ``header_line``, ``row_count``, ``columns`` (one profile per header
    column, in column order) and ``anomalies``.
    """
    if delimiter is None:
        delimiter, quotechar = _sniff_dialect(text)
    else:
        quotechar = '"'
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header": [],
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = list(_read_records(text, delimiter, quotechar))
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = []

    first_index = {}
    for index, name in enumerate(header):
        if name in first_index:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "column": name,
                "column_index": index,
                "first_index": first_index[name],
            })
        else:
            first_index[name] = index

    for line, cells in rows:
        if len(cells) != len(header):
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "column": None,
                "column_index": None,
                "expected_fields": len(header),
                "actual_fields": len(cells),
            })

    columns = []
    for index, name in enumerate(header):
        column_cells = [(line, cells[index] if index < len(cells) else None) for line, cells in rows]
        profile, null_lines, drift = _profile_column(index, name, column_cells, len(rows))
        columns.append(profile)
        if profile["null_rate"] > high_null_threshold:
            anomalies.append({
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "column_index": index,
                "null_rate": profile["null_rate"],
                "null_lines": null_lines,
            })
        for item in drift:
            anomalies.append({"kind": "type_drift", "column": name, "column_index": index, **item})

    anomalies.sort(key=lambda a: (a["line"], -1 if a["column_index"] is None else a["column_index"], a["kind"]))
    report.update(header=header, header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
