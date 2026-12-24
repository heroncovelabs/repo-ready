"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
delimiter is either given or sniffed from the first lines among ``,``, ``;``,
tab and ``|`` (falling back to ``,``); the quote character is always ``"``.
Blank lines are skipped, the first remaining record is the header and every
later record is a data row.

Cells are stripped of surrounding whitespace.  A cell is null when its
lower-cased value is one of ``null_tokens``; missing trailing cells of short
rows are null too, while extra cells of long rows are ignored when profiling.
Every non-null cell is classified as exactly one of:

``int``
    Optional sign followed by ASCII digits.
``float``
    A finite decimal number, optionally with an exponent.
``bool``
    ``true`` or ``false`` in any case.
``iso_date``
    A valid calendar date written as ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is the dominant family of its non-null cells, where ``int``
and ``float`` form one numeric family (reported as ``float`` if any cell is a
float).  Ties go to the family seen first; an all-null column is ``string``.
``min``/``max`` are given for ``int``, ``float`` and ``iso_date`` columns over
the cells of that type and are ``None`` otherwise.

Anomalies
---------
``duplicate_header``
    A header name (after stripping) repeats an earlier column.
``ragged_row``
    A data row has a different number of fields than the header.
``high_null``
    A column's null rate is above ``high_null_threshold``.
``type_drift``
    A non-null cell does not belong to its column's type family.

Each anomaly has ``kind``, the 1-based physical ``line`` where the record
starts (the header line for column-level findings), the 1-based ``column``
(``None`` for whole-row findings), ``message`` and kind-specific details.
Anomalies are sorted by line, column and kind; columns are listed in header
order.  The report holds only JSON-serializable values and is deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DEFAULT_NULL_TOKENS", "TYPE_NAMES", "profile_csv"]

TYPE_NAMES = ("int", "float", "bool", "iso_date", "string")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_LINES = 64
_QUOTECHAR = '"'
_KIND_ORDER = ("duplicate_header", "ragged_row", "high_null", "type_drift")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_TOKENS = frozenset({"true", "false"})


def _classify(value: str) -> str:
    """Return the type name of a stripped, non-null cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if value.lower() in _BOOL_TOKENS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _family(type_name: str) -> str:
    return "number" if type_name in ("int", "float") else type_name


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:_SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with the 1-based line they start on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=_QUOTECHAR)
    records = []
    last_line = 0
    for fields in reader:
        start, last_line = last_line + 1, reader.line_num
        if fields:
            records.append((start, fields))
    return records


def _anomaly(kind: str, line: int, column: int | None, message: str, **details: object) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message, **details}


def _duplicate_headers(header_line: int, names: list[str]) -> list[dict]:
    first_seen: dict[str, int] = {}
    anomalies = []
    for column, name in enumerate(names, start=1):
        if name in first_seen:
            anomalies.append(
                _anomaly(
                    "duplicate_header",
                    header_line,
                    column,
                    f"header {name!r} repeats column {first_seen[name]}",
                    name=name,
                    first_column=first_seen[name],
                )
            )
        else:
            first_seen[name] = column
    return anomalies


def _ragged_rows(rows: list[tuple[int, list[str]]], width: int) -> list[dict]:
    return [
        _anomaly(
            "ragged_row",
            line,
            None,
            f"expected {width} fields, found {len(fields)}",
            expected=width,
            found=len(fields),
        )
        for line, fields in rows
        if len(fields) != width
    ]


def _bounds(type_name: str, values: list[str]) -> tuple[object, object]:
    if type_name == "int":
        numbers: list[float] = [int(value) for value in values]
    elif type_name == "float":
        numbers = [float(value) for value in values]
    elif type_name == "iso_date":
        return min(values), max(values)
    else:
        return None, None
    return min(numbers), max(numbers)


def _profile_column(
    column: int, name: str, cells: list[tuple[int, str]], null_tokens: frozenset[str]
) -> tuple[dict, list[dict]]:
    """Return the column profile and its type-drift anomalies."""
    typed = []
    for line, raw in cells:
        value = raw.strip()
        if value.lower() not in null_tokens:
            typed.append((line, value, _classify(value)))

    family_counts = Counter(_family(type_name) for _, _, type_name in typed)
    dominant = max(family_counts, key=family_counts.__getitem__, default="string")
    conforming = [(value, type_name) for _, value, type_name in typed if _family(type_name) == dominant]
    if dominant == "number":
        column_type = "float" if any(t == "float" for _, t in conforming) else "int"
    else:
        column_type = dominant

    drift = [
        _anomaly(
            "type_drift",
            line,
            column,
            f"column {name!r} expects {column_type}, found {type_name} {value!r}",
            name=name,
            expected=column_type,
            found=type_name,
            value=value,
        )
        for line, value, type_name in typed
        if _family(type_name) != dominant
    ]

    type_counts = Counter(type_name for _, _, type_name in typed)
    row_count = len(cells)
    null_count = row_count - len(typed)
    minimum, maximum = _bounds(column_type, [value for value, _ in conforming])
    profile = {
        "column": column,
        "name": name,
        "type": column_type,
        "row_count": row_count,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": minimum,
        "max": maximum,
        "type_counts": {t: type_counts[t] for t in TYPE_NAMES if type_counts[t]},
    }
    return profile, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] | set[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has ``dialect`` (``delimiter`` and ``quotechar``),
    ``header_line`` (``None`` for empty input), ``row_count``, ``columns`` in
    header order and sorted ``anomalies``; see the module docstring.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    nulls = frozenset(token.strip().lower() for token in null_tokens)

    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": _QUOTECHAR},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]
    anomalies = _duplicate_headers(header_line, names) + _ragged_rows(rows, len(names))
    columns = []
    for index, name in enumerate(names):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        profile, drift = _profile_column(index + 1, name, cells, nulls)
        columns.append(profile)
        anomalies.extend(drift)
        if rows and profile["null_rate"] > high_null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    header_line,
                    index + 1,
                    f"column {name!r} null rate {profile['null_rate']} exceeds {high_null_threshold}",
                    name=name,
                    null_rate=profile["null_rate"],
                )
            )

    anomalies.sort(key=lambda a: (a["line"], a["column"] or 0, _KIND_ORDER.index(a["kind"])))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
