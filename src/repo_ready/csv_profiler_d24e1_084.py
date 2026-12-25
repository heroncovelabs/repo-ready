"""Profile CSV text: dialect, column schema and data-quality anomalies.

Dialect
-------
Unless a delimiter is given, each of ``,``, ``;``, tab and ``|`` is tried on the
header and the one yielding the most fields wins; ties go to the earlier
candidate in that list.  The quote character is always ``"``.

Records
-------
The header is the first non-blank record; empty input has no columns.  A data
record whose field count differs from the header's is *ragged*: it is reported
and left out of all column statistics.  A blank line is one empty value in a
single-column file and a ragged record (zero fields) otherwise.  Line numbers
are 1-based physical lines; a multi-line record is reported at its first line.

Columns
-------
Only the empty string is null; values are never stripped.  Each non-null value
is classified as ``bool`` (``true``/``false``, any case), ``int``, ``float``
(finite decimal or exponent notation), ``iso_date`` (a valid ``YYYY-MM-DD``) or
``string``.  A column takes the type shared by all its non-null values, ``int``
mixed with ``float`` is ``float``, and any other mix (or no values at all) is
``string``.  ``distinct_count`` counts distinct non-null raw strings.  ``min``
and ``max`` are compared by value for the column type (strings by code point)
and are ``None`` when there are no values.

Type drift
----------
The expected type of a column is its most common kind of value, with ``int``
and ``float`` counted together; ties go to the kind seen first.  Values of any
other kind are drift.  Nothing drifts from an expected ``string``, since every
value is a valid string.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["CSVProfileError", "profile_csv"]

_DELIMITERS = (",", ";", "\t", "|")
_BOOLS = {"true": True, "false": False}
_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# Longer integers may not fit in a float, so they are not treated as ``int``.
_MAX_INT_DIGITS = 308


class CSVProfileError(ValueError):
    """Raised when :mod:`csv` cannot parse the input text."""


def _classify(value: str) -> tuple[str, bool | int | float | str]:
    """Return the kind of a non-null ``value`` and its parsed form."""
    lowered = value.lower()
    if lowered in _BOOLS:
        return "bool", _BOOLS[lowered]
    if _INT.fullmatch(value) and len(value.lstrip("+-")) <= _MAX_INT_DIGITS:
        return "int", int(value)
    if _FLOAT.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
    if _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every record in ``text``."""
    # Strict mode stops an unterminated quote from silently swallowing rows.
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    records = []
    start = 1
    try:
        for fields in reader:
            records.append((start, fields))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise CSVProfileError(f"line {start}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the header into most fields."""

    def header_width(delimiter: str) -> int:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        try:
            return len(next((fields for fields in reader if fields), []))
        except csv.Error:
            return 0

    # ``max`` keeps the first of equally wide candidates.
    return max(_DELIMITERS, key=header_width)


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict, list[dict]]:
    """Return the profile and type-drift entries of one column.

    ``cells`` holds ``(line, raw_value)`` pairs from the well-formed records.
    """
    values = [(line, raw, *_classify(raw)) for line, raw in cells if raw != ""]
    kinds = {kind for _, _, kind, _ in values}
    if len(kinds) == 1:
        column_type = next(iter(kinds))
    elif kinds == {"int", "float"}:
        column_type = "float"
    else:
        column_type = "string"

    if column_type == "string":
        bounds = [raw for _, raw, _, _ in values]
    elif column_type == "float":
        bounds = [float(parsed) for _, _, _, parsed in values]
    else:
        bounds = [parsed for _, _, _, parsed in values]

    null_count = len(cells) - len(values)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_count / len(cells) if cells else 0.0,
        "distinct_count": len({raw for _, raw, _, _ in values}),
        "min": min(bounds, default=None),
        "max": max(bounds, default=None),
    }

    families = ["number" if kind in ("int", "float") else kind for _, _, kind, _ in values]
    # ``most_common`` orders equal counts by first appearance.
    expected = Counter(families).most_common(1)[0][0] if families else "string"
    if expected == "string":
        return profile, []
    if expected == "number":
        expected = "float" if "float" in kinds else "int"

    accepted = {"int", "float"} if expected in ("int", "float") else {expected}
    drift = [
        {
            "line": line,
            "column": index,
            "name": name,
            "value": raw,
            "expected_type": expected,
            "actual_type": kind,
        }
        for line, raw, kind, _ in values
        if kind not in accepted
    ]
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and report its data-quality anomalies.

    Args:
        text: The CSV document, header first.  Raises ``TypeError`` when it is
            not a ``str``.
        delimiter: Field delimiter, or ``None`` to detect it.  Must be a single
            character other than ``"``, CR or LF: other types raise
            ``TypeError`` and other strings raise ``ValueError``.
        high_null_threshold: A column is high-null when the file has data rows
            and its null rate is at least this value.  Must be a number
            (``bool`` is rejected, ``TypeError``) from 0 to 1 (``ValueError``).

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter`` and
        ``quotechar``), ``row_count`` (all data records, ragged included),
        ``columns`` (profiles in column order, ``index`` being 1-based) and
        ``anomalies``:

        - ``ragged_rows``: ``line``, ``expected_fields``, ``actual_fields``;
          ordered by line.
        - ``duplicate_headers``: ``name``, ``columns`` (1-based positions),
          ``line``; ordered by first position.  Names are compared exactly.
        - ``high_null_columns``: ``column``, ``name``, ``null_rate``; in column
          order.
        - ``type_drift``: ``line``, ``column``, ``name``, ``value``,
          ``expected_type``, ``actual_type``; ordered by column, then line.

    Raises:
        CSVProfileError: When the text is malformed, such as an unterminated
            quoted field or text following a closing quote, or :mod:`csv`
            otherwise cannot parse it.  The message starts with the first line
            of the failing record.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in '"\r\n':
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError(
            f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}"
        )
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be from 0 to 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _records(text, delimiter)
    header_at = next((i for i, (_, fields) in enumerate(records) if fields), len(records))
    header_line, header = records[header_at] if header_at < len(records) else (1, [])
    data = records[header_at + 1 :]

    cells: list[list[tuple[int, str]]] = [[] for _ in header]
    ragged = []
    for line, fields in data:
        if not fields and len(header) == 1:
            fields = [""]
        if len(fields) != len(header):
            ragged.append(
                {"line": line, "expected_fields": len(header), "actual_fields": len(fields)}
            )
            continue
        for column, value in zip(cells, fields):
            column.append((line, value))

    columns = []
    drift = []
    positions: dict[str, list[int]] = {}
    for index, (name, column) in enumerate(zip(header, cells), start=1):
        profile, column_drift = _profile_column(index, name, column)
        columns.append(profile)
        drift.extend(column_drift)
        positions.setdefault(name, []).append(index)

    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": len(data),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": [
                {"name": name, "columns": found, "line": header_line}
                for name, found in positions.items()
                if len(found) > 1
            ],
            "high_null_columns": [
                {"column": c["index"], "name": c["name"], "null_rate": c["null_rate"]}
                for c, column in zip(columns, cells)
                if column and c["null_rate"] >= high_null_threshold
            ],
            "type_drift": drift,
        },
    }
