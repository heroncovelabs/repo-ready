"""Profile CSV text: dialect, column schema and data-quality anomalies.

Dialect
-------
The delimiter is chosen from ``,``, ``;``, tab and ``|`` by how consistently it
splits the first records into two or more fields (comma wins ties and is the
fallback).  The quote character is ``"`` unless more fields are wrapped in
``'``.  A leading byte order mark is ignored.

Records
-------
The first non-blank record is the header.  Line numbers are 1-based physical
lines; a record spanning several lines is reported at its first line.  Blank
lines are skipped and listed in ``blank_lines``, except after a one-column
header, where a blank line is a row holding a null.  In a ragged row, missing
cells count as null and surplus cells are ignored.

Columns
-------
Surrounding whitespace is stripped from header names and cells.  A cell is null
when its lower-cased text is in ``null_values``.  Every other cell is an
``int``, ``float``, ``bool`` (true/false/yes/no), ``iso_date`` (a valid
``YYYY-MM-DD``) or ``string``.  A column takes the type held by a strict
majority of its non-null cells, where ints and floats count together as one
numeric type (``float`` if any cell is a float).  Without such a majority, or
without non-null cells, the column is a ``string``.  Cells that do not fit a
non-string column type are reported as type drift and left out of ``min`` and
``max``.  String bounds are compared by code point; bool columns have none.

Only the Python standard library is used; results are fully deterministic and
JSON-serializable.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DEFAULT_NULL_VALUES", "profile_csv"]

DEFAULT_NULL_VALUES = ("", "null", "none", "na", "n/a", "nan")

_DELIMITERS = (",", ";", "\t", "|")
_SAMPLE_RECORDS = 100
# Longer integers are treated as strings so that bounds stay serializable.
_MAX_INT_DIGITS = 300
_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOLS = {"true": True, "yes": True, "false": False, "no": False}


def _detect_quotechar(text: str) -> str:
    """Return the character that wraps the most whole fields."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    def wrapped(quote: str) -> int:
        pattern = rf"(?:^|(?<=[,;\t|])){quote}[^{quote}\n]*{quote}(?=$|[,;\t|])"
        return len(re.findall(pattern, normalized, re.MULTILINE))

    return "'" if wrapped("'") > wrapped('"') else '"'


def _detect_delimiter(text: str, quotechar: str) -> str:
    """Return the candidate that splits the leading records most consistently."""
    best = ","
    best_score: tuple[float, bool, int] | None = None
    for delimiter in _DELIMITERS:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
        widths: list[int] = []
        try:
            for record in reader:
                if record:
                    widths.append(len(record))
                    if len(widths) == _SAMPLE_RECORDS:
                        break
        except csv.Error:
            pass
        if not widths:
            continue
        counts = Counter(widths)
        modal = max(counts, key=lambda width: (counts[width], width))
        if modal < 2:
            continue
        score = (counts[modal] / len(widths), widths[0] == modal, modal)
        if best_score is None or score > best_score:
            best, best_score = delimiter, score
    return best


def _classify(value: str) -> tuple[str, object]:
    """Return ``(type_name, parsed_value)`` for a non-null cell."""
    if _INT.fullmatch(value):
        if len(value.lstrip("+-")) <= _MAX_INT_DIGITS:
            return "int", int(value)
    elif _FLOAT.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
    elif value.lower() in _BOOLS:
        return "bool", _BOOLS[value.lower()]
    elif _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return "iso_date", value
    return "string", value


def _column_type(counts: Counter) -> str:
    total = sum(counts.values())
    numeric = counts["int"] + counts["float"]
    if numeric * 2 > total:
        return "float" if counts["float"] else "int"
    for name in ("bool", "iso_date"):
        if counts[name] * 2 > total:
            return name
    return "string"


def _profile_column(index: int, name: str, cells: list[tuple[int, str]], nulls: frozenset) -> tuple[dict, list[dict]]:
    """Profile one column from its ``(line, value)`` cells."""
    present = [(line, value, *_classify(value)) for line, value in cells if value.lower() not in nulls]
    counts = Counter(kind for _, _, kind, _ in present)
    column_type = _column_type(counts)

    bounded: list = []
    drift: list[dict] = []
    for line, value, kind, parsed in present:
        if column_type == "string":
            bounded.append(value)
        elif kind == column_type or (column_type == "float" and kind == "int"):
            bounded.append(float(parsed) if column_type == "float" else parsed)
        else:
            drift.append(
                {"line": line, "column": index, "name": name, "expected": column_type, "actual": kind, "value": value}
            )
    if column_type == "bool":
        bounded = []

    null_count = len(cells) - len(present)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": {kind: counts[kind] for kind in sorted(counts)},
        "null_count": null_count,
        "null_rate": round(null_count / len(cells), 6) if cells else 0.0,
        "distinct_count": len({value for _, value, _, _ in present}),
        "min": min(bounded, default=None),
        "max": max(bounded, default=None),
    }
    return profile, drift


def profile_csv(text: str, *, delimiter=None, null_values=DEFAULT_NULL_VALUES, high_null_threshold=0.5) -> dict:
    """Profile CSV ``text`` as described in the module docstring.

    Args:
        text: The decoded CSV document.
        delimiter: A single character to use instead of detecting one.
        null_values: Cell texts meaning "no value", matched case-insensitively.
            The empty cell is always null.
        high_null_threshold: A column whose null rate is at least this number,
            between 0 and 1, is reported; columns with no nulls never are.

    Returns:
        A dict with ``dialect``, ``header_line`` (``None`` for empty input),
        ``row_count``, ``column_count``, ``blank_lines``, ``columns`` (in file
        order), ``anomalies`` (``duplicate_headers``, ``ragged_rows``,
        ``high_null_columns`` and ``type_drift``, the last sorted by column,
        then line) and ``ok`` (true when there are no anomalies).

    Raises:
        TypeError: ``text`` is not a ``str``.
        ValueError: An argument is out of range or the CSV is malformed.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None and (
        not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\"'\r\n"
    ):
        raise ValueError("delimiter must be a single non-quote, non-newline character")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold}")

    text = text.removeprefix("\ufeff")
    nulls = frozenset(value.strip().lower() for value in null_values) | {""}
    quotechar = _detect_quotechar(text)
    if delimiter is None:
        delimiter = _detect_delimiter(text, quotechar)
    terminator = re.search(r"\r\n|\r|\n", text)

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar, strict=True)
    header: list[str] | None = None
    header_line: int | None = None
    cells: list[list[tuple[int, str]]] = []
    blank_lines: list[int] = []
    ragged: list[dict] = []
    row_count = 0
    line = 1
    try:
        for record in reader:
            if not record and header is not None and len(header) == 1:
                record = [""]
            if not record:
                blank_lines.append(line)
            elif header is None:
                header = [name.strip() for name in record]
                header_line = line
                cells = [[] for _ in header]
            else:
                row_count += 1
                if len(record) != len(header):
                    ragged.append({"line": line, "expected": len(header), "actual": len(record)})
                for position, column in enumerate(cells):
                    value = record[position].strip() if position < len(record) else ""
                    column.append((line, value))
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV in record starting at line {line}: {exc}") from exc

    names = header or []
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names, 1):
        positions.setdefault(name, []).append(index)
    duplicates = [
        {"line": header_line, "name": name, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns: list[dict] = []
    high_null: list[dict] = []
    type_drift: list[dict] = []
    for index, (name, values) in enumerate(zip(names, cells), 1):
        profile, drift = _profile_column(index, name, values, nulls)
        columns.append(profile)
        type_drift.extend(drift)
        nulls_found = profile["null_count"]
        if nulls_found and nulls_found / row_count >= high_null_threshold:
            high_null.append({"column": index, "name": name, "null_rate": profile["null_rate"]})

    anomalies = {
        "duplicate_headers": duplicates,
        "ragged_rows": ragged,
        "high_null_columns": high_null,
        "type_drift": type_drift,
    }
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": quotechar,
            "line_terminator": terminator.group() if terminator else None,
        },
        "header_line": header_line,
        "row_count": row_count,
        "column_count": len(names),
        "blank_lines": blank_lines,
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }
