"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`render_table` takes a sequence of mappings
(the records) and a sequence of :class:`Column` definitions (or plain keys)
and renders them as an aligned table:

- ``style="ascii"`` draws ``+---+`` borders around the header and body;
- ``style="markdown"`` emits a GitHub-flavoured pipe table whose separator
  row carries the column alignment (``:---``, ``---:``, ``:---:``).

Cell values may be ``str``, ``int``, ``float``, ``bool`` or ``None``; anything
else is rejected.  Control characters are escaped (``\\n``, ``\\t``,
``\\x1b``...) so every row stays on one line, and Markdown output also escapes
``|`` and ``\\``.  A column's ``max_width`` truncates longer cells, headers
included, with an ellipsis; truncation never splits an escape sequence.

Rows keep their input order unless ``sort_by`` names columns to sort on.
Sorting is stable: numbers sort numerically before text, and ``None`` sorts
last.  Widths are measured in code points, so wide glyphs are not accounted
for.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "format_cell",
    "render_table",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("ascii", "markdown")

_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_MARKDOWN_ESCAPES = {"|": "\\|", "\\": "\\\\"}
_MARKDOWN_MIN_RULE = 3


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key``, its header and layout options."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and not isinstance(self.header, str):
            raise ValueError(f"column header must be a string, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None and (
            isinstance(self.max_width, bool)
            or not isinstance(self.max_width, int)
            or self.max_width < 1
        ):
            raise ValueError(f"max_width must be a positive integer, got {self.max_width!r}")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def format_cell(value: object) -> str:
    """Return the unescaped text of a cell value; reject unsupported types."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(f"unsupported cell value of type {type(value).__name__}: {value!r}")


def _escape_tokens(text: str, style: str) -> list[str]:
    """Split ``text`` into escaped pieces, one per source character."""
    tokens = []
    for char in text:
        if style == "markdown" and char in _MARKDOWN_ESCAPES:
            tokens.append(_MARKDOWN_ESCAPES[char])
        elif char in _CONTROL_ESCAPES:
            tokens.append(_CONTROL_ESCAPES[char])
        elif ord(char) < 32 or ord(char) == 127:
            tokens.append(f"\\x{ord(char):02x}")
        else:
            tokens.append(char)
    return tokens


def _fit(text: str, max_width: int | None, style: str, ellipsis: str) -> str:
    """Escape ``text`` and truncate it to at most ``max_width`` characters."""
    tokens = _escape_tokens(text, style)
    escaped = "".join(tokens)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    marker = ellipsis if len(ellipsis) < max_width else ""
    budget = max_width - len(marker)
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + marker


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _sort_key(value: object) -> tuple[int, float | str]:
    if value is None:
        return (2, "")
    # NaN is not ordered against numbers, so it sorts as its text instead.
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
        return (0, value)
    return (1, format_cell(value))


def _normalize_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects or keys")
    if not columns:
        raise ValueError("at least one column is required")
    normalized = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError(f"column must be a Column or a string key, got {column!r}")
        normalized.append(column)
    keys = [column.key for column in normalized]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {duplicates}")
    return normalized


def _validate_records(
    records: Sequence[Mapping[str, object]], columns: list[Column]
) -> None:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        for column in columns:
            if column.key not in record:
                raise ValueError(f"record {index} is missing column {column.key!r}")
            try:
                format_cell(record[column.key])
            except TypeError as error:
                raise TypeError(f"record {index}, column {column.key!r}: {error}") from None


def render_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column | str],
    *,
    style: str = "ascii",
    sort_by: Sequence[str] = (),
    ellipsis: str = "...",
) -> str:
    """Render ``records`` as a table; lines are joined by ``\\n``, no trailing newline."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(ellipsis, str):
        raise TypeError(f"ellipsis must be a string, got {ellipsis!r}")
    if isinstance(sort_by, str):
        raise TypeError("sort_by must be a sequence of column keys, not a string")
    cols = _normalize_columns(columns)
    _validate_records(records, cols)
    keys = {column.key for column in cols}
    unknown = [key for key in sort_by if key not in keys]
    if unknown:
        raise ValueError(f"sort_by names unknown columns: {unknown}")

    rows = list(records)
    if sort_by:
        rows.sort(key=lambda record: tuple(_sort_key(record[key]) for key in sort_by))

    header = [_fit(column.title, column.max_width, style, ellipsis) for column in cols]
    body = [
        [
            _fit(format_cell(record[column.key]), column.max_width, style, ellipsis)
            for column in cols
        ]
        for record in rows
    ]
    min_width = _MARKDOWN_MIN_RULE if style == "markdown" else 1
    widths = [
        max([min_width, len(header[i])] + [len(row[i]) for row in body])
        for i in range(len(cols))
    ]

    def line(cells: list[str], aligns: list[str]) -> str:
        padded = [_pad(cell, widths[i], aligns[i]) for i, cell in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    header_line = line(header, ["left"] * len(cols))
    body_lines = [line(row, [column.align for column in cols]) for row in body]

    if style == "markdown":
        rules = []
        for column, width in zip(cols, widths):
            if column.align == "right":
                rules.append("-" * (width - 1) + ":")
            elif column.align == "center":
                rules.append(":" + "-" * (width - 2) + ":")
            else:
                rules.append(":" + "-" * (width - 1))
        return "\n".join([header_line, "| " + " | ".join(rules) + " |", *body_lines])

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, header_line, border]
    if body_lines:
        lines += [*body_lines, border]
    return "\n".join(lines)
