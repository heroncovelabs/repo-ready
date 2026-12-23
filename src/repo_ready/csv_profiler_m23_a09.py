"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

Dialect
-------
The delimiter is one of ``,``, ``;``, tab and ``|``.  The one that splits the
header and splits the sampled records most consistently wins; ties go to the
wider split, then to that order.  Input with none of them is a single column
with delimiter ``,``.  The quote character is ``"`` unless more fields are
wrapped in ``'``.  Either may be passed explicitly instead.

Values
------
Cells are stripped of surrounding whitespace.  A cell is null when it matches
one of ``null_values`` (case-insensitive).  Other cells are classified as:

``int``
    ASCII digits with an optional sign.  Numbers with a leading zero such as
    ``007`` are identifiers and stay ``string``.
``float``
    A finite decimal number with a point or an exponent.
``bool``
    ``true``, ``false``, ``yes`` or ``no`` in any case.
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

A column takes the type held by more than half of its non-null cells, with
ints and floats counted together (``float`` if any float is present).  Without
such a majority, or with no non-null cells, it is ``string``.  Cells that do
not fit the column type are reported as type drift and are left out of ``min``
and ``max``.  They still count towards ``distinct_count``.

Rows
----
Line numbers are 1-based physical lines; a record spanning several lines is
reported at its first.  Blank lines are skipped, except in a single-column
file after the header, where each is a null cell.  In ragged rows, missing
cells count as null and extra cells are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import json
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DEFAULT_NULL_VALUES", "detect_dialect", "profile_csv", "profile_to_json"]

DEFAULT_NULL_VALUES = ("", "null", "none", "na", "n/a", "nan")

_DELIMITERS = (",", ";", "\t", "|")
_SAMPLE_RECORDS = 100
_SAMPLE_CHARS = 65536
_INT = re.compile(r"[+-]?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(
    r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOLS = {"true": True, "yes": True, "false": False, "no": False}


def _prepare(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return text.removeprefix("\ufeff")


def _detect_quotechar(sample: str) -> str:
    def wrapped(quote: str) -> int:
        pattern = (
            rf"(?<![^,;\t|\r\n]){quote}[^{quote}\r\n]*{quote}(?![^,;\t|\r\n])"
        )
        return len(re.findall(pattern, sample))

    return "'" if wrapped("'") > wrapped('"') else '"'


def _sample_widths(text: str, delimiter: str, quotechar: str) -> list[int]:
    """Return the field counts of the first non-blank records."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar
    )
    widths: list[int] = []
    try:
        for row in reader:
            if row:
                widths.append(len(row))
                if len(widths) == _SAMPLE_RECORDS:
                    break
    except csv.Error:
        pass  # Strict parsing reports the error with its line number.
    return widths


def detect_dialect(text: str, *, delimiter=None, quotechar=None) -> dict:
    """Return the ``delimiter``, ``quotechar`` and ``line_terminator`` of ``text``.

    An explicit ``delimiter`` or ``quotechar`` is used as given.
    """
    text = _prepare(text)
    if quotechar is None:
        quotechar = _detect_quotechar(text[:_SAMPLE_CHARS])
    if delimiter is None:
        delimiter = ","
        best = None
        for candidate in _DELIMITERS:
            widths = _sample_widths(text, candidate, quotechar)
            if not widths:
                continue
            counts = Counter(widths)
            # On equal frequency, prefer the header's width.
            modal = max(counts, key=lambda w: (counts[w], w == widths[0], w))
            if modal < 2:
                continue
            score = (widths[0] > 1, counts[modal] / len(widths), modal)
            if best is None or score > best:
                delimiter, best = candidate, score
    newline = re.search(r"\r\n|\r|\n", text)
    return {
        "delimiter": delimiter,
        "quotechar": quotechar,
        "line_terminator": newline.group() if newline else "\n",
    }


def _records(text: str, delimiter: str, quotechar: str):
    """Yield ``(first_line, cells)`` for every record, including blank ones."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quotechar=quotechar,
        strict=True,
    )
    line = 1
    try:
        for row in reader:
            yield line, row
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV in record at line {line}: {exc}") from exc


def _classify(value: str) -> str:
    if value.lower() in _BOOLS:
        return "bool"
    if _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    # float() of a huge digit string is inf, which JSON cannot carry.
    if _FLOAT.fullmatch(value) and math.isfinite(float(value)):
        return "int" if _INT.fullmatch(value) else "float"
    return "string"


def _column_type(kinds: Counter) -> str:
    total = sum(kinds.values())
    if (kinds["int"] + kinds["float"]) * 2 > total:
        return "float" if kinds["float"] else "int"
    for kind in ("bool", "iso_date"):
        if kinds[kind] * 2 > total:
            return kind
    return "string"


def _fits(kind: str, column_type: str) -> bool:
    return (
        column_type == "string"
        or kind == column_type
        or (column_type == "float" and kind == "int")
    )


def _bounds(values: list[str], column_type: str) -> tuple:
    if not values:
        return None, None
    if column_type == "int":
        converted = [int(value) for value in values]
    elif column_type == "float":
        converted = [float(value) for value in values]
    elif column_type == "bool":
        converted = [_BOOLS[value.lower()] for value in values]
    else:
        converted = values  # ISO dates order correctly as strings.
    return min(converted), max(converted)


def profile_csv(
    text: str,
    *,
    delimiter=None,
    quotechar=None,
    has_header=True,
    null_values=DEFAULT_NULL_VALUES,
    high_null_threshold=0.5,
) -> dict:
    """Profile CSV ``text`` and report its anomalies.

    Args:
        text: The CSV document.  A leading byte order mark is ignored.
        delimiter: Field delimiter; detected when ``None``.
        quotechar: Quote character; detected when ``None``.
        has_header: Whether the first record names the columns.  Without a
            header the names are ``column_1``, ``column_2``, and so on.
        null_values: Strings treated as null, compared case-insensitively.
        high_null_threshold: A column is high-null when its null rate is at
            least this value, which must be in ``(0, 1]``.

    Returns:
        A JSON-serializable dict with ``dialect``, ``row_count`` (data rows),
        ``column_count``, ``columns`` (in column order), ``anomalies`` and
        ``ok`` (true when there are no anomalies).  Column positions are
        1-based.

    Raises:
        TypeError: ``text`` is not a ``str``.
        ValueError: The threshold is out of range or the CSV is malformed,
            for example by an unterminated quoted field.
    """
    text = _prepare(text)
    if not 0 < high_null_threshold <= 1:
        raise ValueError(
            f"high_null_threshold must be in (0, 1], got {high_null_threshold}"
        )
    dialect = detect_dialect(text, delimiter=delimiter, quotechar=quotechar)
    dialect["has_header"] = bool(has_header)
    nulls = {value.strip().lower() for value in null_values}

    names: list[str] = []
    header_line = None
    rows: list[tuple[int, list[str]]] = []
    ragged: list[dict] = []
    width = None
    for line, row in _records(text, dialect["delimiter"], dialect["quotechar"]):
        if width is None:
            if not row:
                continue
            width = len(row)
            if has_header:
                names = [cell.strip() for cell in row]
                header_line = line
                continue
            names = [f"column_{index}" for index in range(1, width + 1)]
        if not row:
            if width != 1:
                continue
            row = [""]
        if len(row) != width:
            ragged.append({"line": line, "expected": width, "actual": len(row)})
        rows.append((line, row))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names, 1):
        positions.setdefault(name, []).append(index)
    duplicates = [
        {"name": name, "columns": found, "line": header_line}
        for name, found in positions.items()
        if len(found) > 1
    ]

    columns: list[dict] = []
    high_null: list[dict] = []
    drift: list[dict] = []
    for offset, name in enumerate(names):
        null_lines: list[int] = []
        cells: list[tuple[int, str, str]] = []
        for line, row in rows:
            value = row[offset].strip() if offset < len(row) else ""
            if value.lower() in nulls:
                null_lines.append(line)
            else:
                cells.append((line, value, _classify(value)))

        column_type = _column_type(Counter(kind for _, _, kind in cells))
        conforming = []
        for line, value, kind in cells:
            if _fits(kind, column_type):
                conforming.append(value)
            else:
                drift.append(
                    {
                        "line": line,
                        "column": offset + 1,
                        "name": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

        null_rate = len(null_lines) / len(rows) if rows else 0.0
        low, high = _bounds(conforming, column_type)
        columns.append(
            {
                "index": offset + 1,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": round(null_rate, 6),
                "distinct_count": len({value for _, value, _ in cells}),
                "min": low,
                "max": high,
            }
        )
        if rows and null_rate >= high_null_threshold:
            high_null.append(
                {
                    "column": offset + 1,
                    "name": name,
                    "null_rate": round(null_rate, 6),
                    "lines": null_lines,
                }
            )

    anomalies = {
        "ragged_rows": ragged,
        "duplicate_headers": duplicates,
        "high_null_columns": high_null,
        "type_drift": drift,
    }
    return {
        "dialect": dialect,
        "row_count": len(rows),
        "column_count": len(names),
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }


def profile_to_json(text: str, **options) -> str:
    """Return :func:`profile_csv` of ``text`` as a canonical JSON document."""
    return json.dumps(profile_csv(text, **options), sort_keys=True, allow_nan=False)
