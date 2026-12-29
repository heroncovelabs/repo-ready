"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d29a-155, ``table_align``).

:func:`render_table` takes records as mappings whose keys are column keys and
whose values are scalars (``str``, ``int``, ``float``, ``bool`` or ``None``).
Columns are described by :class:`Column`, which controls the header text,
alignment and an optional maximum cell width.  The output is:

- ``"ascii"``: a grid bordered with ``+``, ``-`` and ``|``;
- ``"markdown"``: a GitHub-flavoured pipe table.

Rendering rules:

- ``None`` renders as an empty cell; ``True``/``False`` render as
  ``True``/``False``; floats must be finite.
- Control characters (``\\n``, ``\\r``, ``\\t`` and other C0 or DEL characters)
  are escaped as visible sequences so each cell stays on one line.  Markdown
  additionally escapes ``\\`` and ``|``.
- Cells wider than ``Column.max_width`` are truncated, using ``...`` as the
  ellipsis when the width allows it.  Truncation happens after escaping, so
  widths refer to the rendered text.
- Rows keep their input order unless ``sort_by`` names a column; the sort is
  stable on the rendered cell text.

Every record and every value is validated, including values under keys that
are not columns, so malformed input is rejected rather than silently ignored.
Invalid input raises :class:`TypeError` for a wrong type and
:class:`ValueError` for a wrong value.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ALIGNMENTS",
    "FORMATS",
    "Cell",
    "Column",
    "escape_cell",
    "render_table",
    "truncate_text",
]

Cell = Union[str, int, float, bool, None]

FORMATS: tuple[str, ...] = ("ascii", "markdown")
ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")

ELLIPSIS = "..."
_MARKDOWN_MIN_WIDTH = 3
_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


@dataclass(frozen=True)
class Column:
    """A table column.

    ``key`` names the field in each record.  ``header`` defaults to ``key``.
    ``max_width`` is ``None`` for no limit, otherwise an int of at least 1.
    """

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("Column.key must be a str")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if self.header is not None:
            if not isinstance(self.header, str):
                raise TypeError("Column.header must be a str or None")
            if not self.header:
                raise ValueError("Column.header must not be empty")
        if not isinstance(self.align, str):
            raise TypeError("Column.align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("Column.max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("Column.max_width must be at least 1")

    @property
    def title(self) -> str:
        """The header text, defaulting to the column key."""
        return self.key if self.header is None else self.header


def _check_text(value: str, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str")
    return value


def _format_cell(value: object, key: str) -> str:
    """Return the unescaped text of one scalar value."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # int exceeds the interpreter's digit limit
            raise ValueError(f"value for {key!r} is too large to render") from exc
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"value for {key!r} must be a finite float")
        return repr(value)
    raise TypeError(
        f"value for {key!r} must be str, int, float, bool or None, "
        f"not {type(value).__name__}"
    )


def escape_cell(text: str, fmt: str = "ascii") -> str:
    """Escape ``text`` so it fits on one table cell in format ``fmt``.

    Control characters become visible escape sequences.  For ``"markdown"``,
    backslashes and pipes are also escaped.
    """
    _check_text(text, "text")
    if not isinstance(fmt, str):
        raise TypeError("fmt must be a str")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}")
    out: list[str] = []
    for ch in text:
        if fmt == "markdown" and ch == "\\":
            out.append("\\\\")
        elif fmt == "markdown" and ch == "|":
            out.append("\\|")
        elif ch in _ESCAPES:
            out.append(_ESCAPES[ch])
        elif ord(ch) < 32 or ord(ch) == 127:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def truncate_text(text: str, width: int) -> str:
    """Return ``text`` cut to at most ``width`` characters.

    When ``width`` is at least 4 the cut text ends with ``...``.
    """
    _check_text(text, "text")
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an int")
    if width < 1:
        raise ValueError("width must be at least 1")
    if len(text) <= width:
        return text
    if width <= len(ELLIPSIS):
        return text[:width]
    return text[: width - len(ELLIPSIS)] + ELLIPSIS


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Iterable):
        raise TypeError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError("columns must contain only Column instances")
        if col.key in seen:
            raise ValueError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_records(rows: object) -> list[Mapping[str, object]]:
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise TypeError("rows must be a sequence of mappings")
    records: list[Mapping[str, object]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("every row must be a mapping")
        for key, value in row.items():
            if not isinstance(key, str):
                raise TypeError("record keys must be str")
            _format_cell(value, key)  # validates the type and value
        records.append(row)
    return records


def render_table(
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    fmt: str = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``rows`` as a table in format ``fmt``.

    ``rows`` may be empty, which renders the header only.  Every column key must
    be present in each record.  ``sort_by`` optionally names a column key to
    sort rows by, stably, on the rendered text.  The result has no trailing
    newline.
    """
    if not isinstance(fmt, str):
        raise TypeError("fmt must be a str")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}")
    cols = _validate_columns(columns)
    records = _validate_records(rows)
    keys = {col.key for col in cols}
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError("sort_by must be a str or None")
        if sort_by not in keys:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")

    grid: list[list[str]] = []
    for record in records:
        for col in cols:
            if col.key not in record:
                raise ValueError(f"record is missing column {col.key!r}")
        grid.append([_format_cell(record[col.key], col.key) for col in cols])

    headers = [escape_cell(col.title, fmt) for col in cols]
    body: list[list[str]] = []
    for line in grid:
        body.append([escape_cell(text, fmt) for text in line])

    if sort_by is not None:
        index = [col.key for col in cols].index(sort_by)
        order = sorted(range(len(body)), key=lambda i: body[i][index])
        body = [body[i] for i in order]

    body = [
        [
            truncate_text(text, col.max_width) if col.max_width is not None else text
            for text, col in zip(line, cols)
        ]
        for line in body
    ]
    headers = [
        truncate_text(text, col.max_width) if col.max_width is not None else text
        for text, col in zip(headers, cols)
    ]

    min_width = _MARKDOWN_MIN_WIDTH if fmt == "markdown" else 1
    widths = []
    for c, col in enumerate(cols):
        w = max([len(headers[c])] + [len(line[c]) for line in body])
        widths.append(max(w, min_width))

    if fmt == "markdown":
        return _render_markdown(headers, body, cols, widths)
    return _render_ascii(headers, body, cols, widths)


def _render_ascii(
    headers: list[str], body: list[list[str]], cols: Sequence[Column], widths: list[int]
) -> str:
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: Sequence[str]) -> str:
        parts = [
            " " + _pad(text, w, a) + " " for text, w, a in zip(cells, widths, aligns)
        ]
        return "|" + "|".join(parts) + "|"

    aligns = [col.align for col in cols]
    out = [rule, line(headers, ["left"] * len(cols)), rule]
    out.extend(line(row, aligns) for row in body)
    out.append(rule)
    return "\n".join(out)


def _render_markdown(
    headers: list[str], body: list[list[str]], cols: Sequence[Column], widths: list[int]
) -> str:
    def line(cells: list[str], aligns: Sequence[str]) -> str:
        parts = [_pad(text, w, a) for text, w, a in zip(cells, widths, aligns)]
        return "| " + " | ".join(parts) + " |"

    separators: list[str] = []
    for col, w in zip(cols, widths):
        if col.align == "right":
            separators.append("-" * (w - 1) + ":")
        elif col.align == "center":
            separators.append(":" + "-" * (w - 2) + ":")
        else:
            separators.append("-" * w)
    aligns = [col.align for col in cols]
    out = [
        line(headers, ["left"] * len(cols)),
        "| " + " | ".join(separators) + " |",
    ]
    out.extend(line(row, aligns) for row in body)
    return "\n".join(out)
