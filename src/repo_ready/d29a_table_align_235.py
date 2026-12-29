"""Format structured records as deterministic ASCII or Markdown tables.

Variant d29a-235 of the ``table_align`` utility.  Pure standard library.

:func:`build_table` takes an iterable of mappings (records) and a sequence of
:class:`Column` specs.  Each column selects one record key, and may set a
header, an alignment, and a maximum width.  Cell values must be ``str``,
``int``, ``bool``, finite ``float`` or ``None`` (rendered as an empty cell).

Processing order for every cell, so the output is always well formed:

1. Convert the value to text.
2. Escape it for the target style: control characters become spaces; for
   ``"ascii"`` non-ASCII characters become ``?``; for ``"markdown"`` the
   characters ``\\`` and ``|`` are backslash-escaped.
3. Truncate to ``max_width`` characters, counting escaped output, never
   splitting an escape sequence.  Truncated text ends with ``...`` when
   ``max_width`` is at least 4.
4. Pad to the column width according to the column alignment.

Rows keep input order unless ``sort_by`` names a column; sorting is stable
and compares the converted text, so output is deterministic.

Invalid arguments and malformed records raise :class:`TypeError` when the
type is wrong and :class:`ValueError` when the value is out of range.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "AlignedTable",
    "Column",
    "align_text",
    "build_table",
    "escape_cell",
    "render_table",
    "truncate_text",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported output styles.
STYLES = ("ascii", "markdown")

_ELLIPSIS = "..."
_MIN_MARKDOWN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """A table column: the record ``key`` it reads and how it is shown.

    ``header`` defaults to ``key``.  ``max_width`` of ``None`` means no limit.
    """

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None


@dataclass(frozen=True)
class AlignedTable:
    """A table whose cells are escaped, truncated and measured.

    ``headers`` and ``rows`` hold the escaped, truncated text before padding.
    ``widths`` and ``alignments`` hold one entry per column.
    """

    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    widths: tuple[int, ...]
    alignments: tuple[str, ...]
    style: str


def _check_style(style: object) -> str:
    if not isinstance(style, str):
        raise TypeError(f"style must be a str, got {type(style).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    return style


def _check_align(align: object) -> str:
    if not isinstance(align, str):
        raise TypeError(f"align must be a str, got {type(align).__name__}")
    if align not in ALIGNMENTS:
        raise ValueError(f"align must be one of {ALIGNMENTS}, got {align!r}")
    return align


def _check_width(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{field} must be at least 1, got {value}")
    return value


def _check_max_width(value: object) -> int | None:
    if value is None:
        return None
    return _check_width(value, "max_width")


def _check_column(column: object) -> Column:
    if not isinstance(column, Column):
        raise TypeError(f"columns must be Column instances, got {type(column).__name__}")
    if not isinstance(column.key, str):
        raise TypeError(f"column key must be a str, got {type(column.key).__name__}")
    if not column.key:
        raise ValueError("column key must not be empty")
    if column.header is not None and not isinstance(column.header, str):
        raise TypeError(f"column header must be a str or None, got {type(column.header).__name__}")
    _check_align(column.align)
    _check_max_width(column.max_width)
    return column


def _check_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Iterable):
        raise TypeError("columns must be a sequence of Column instances")
    checked = tuple(_check_column(c) for c in columns)
    if not checked:
        raise ValueError("at least one column is required")
    keys = [c.key for c in checked]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {duplicates}")
    return checked


def _value_text(value: object, where: str) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{where} must be a finite number, got {value!r}")
        return repr(value)
    raise TypeError(f"{where} has unsupported type {type(value).__name__}")


def _escape_tokens(text: str, style: str) -> list[str]:
    tokens: list[str] = []
    for char in text:
        code = ord(char)
        if code < 32 or code == 127:
            tokens.append(" ")
        elif style == "ascii":
            tokens.append(char if code < 127 else "?")
        elif char in ("\\", "|"):
            tokens.append("\\" + char)
        else:
            tokens.append(char)
    return tokens


def _fit(tokens: list[str], max_width: int | None) -> str:
    total = sum(len(t) for t in tokens)
    if max_width is None or total <= max_width:
        return "".join(tokens)
    ellipsis = max_width >= len(_ELLIPSIS) + 1
    budget = max_width - len(_ELLIPSIS) if ellipsis else max_width
    kept: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        kept.append(token)
        used += len(token)
    return "".join(kept) + (_ELLIPSIS if ellipsis else "")


def escape_cell(text: str, style: str = "ascii") -> str:
    """Return ``text`` escaped for ``style`` (``"ascii"`` or ``"markdown"``)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return "".join(_escape_tokens(text, _check_style(style)))


def truncate_text(text: str, max_width: int) -> str:
    """Return ``text`` cut to at most ``max_width`` characters.

    Text longer than ``max_width`` ends with ``...`` when ``max_width`` is at
    least 4; shorter limits keep only the leading characters.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    width = _check_width(max_width, "max_width")
    return _fit(list(text), width)


def align_text(text: str, width: int, align: str = "left") -> str:
    """Pad ``text`` with spaces to exactly ``width`` characters.

    Text already wider than ``width`` is returned unchanged.  ``center``
    puts the extra space on the right.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    target = _check_width(width, "width")
    mode = _check_align(align)
    gap = max(0, target - len(text))
    if mode == "right":
        return " " * gap + text
    if mode == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def build_table(
    records: Iterable[Mapping[str, object]],
    columns: Iterable[Column],
    *,
    style: str = "ascii",
    sort_by: str | None = None,
) -> AlignedTable:
    """Convert ``records`` into an :class:`AlignedTable` with ``columns``.

    Every record must be a mapping that holds every column key.  Every value
    in every record, including keys not in ``columns``, must be a supported
    scalar; keys must be ``str``.  ``sort_by`` must name a column key.  Empty
    ``records`` produce a header-only table.
    """
    style = _check_style(style)
    checked = _check_columns(columns)
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError(f"sort_by must be a str or None, got {type(sort_by).__name__}")
        if sort_by not in {c.key for c in checked}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")

    body: list[list[str]] = []
    for index, record in enumerate(records):
        where = f"record {index}"
        if not isinstance(record, Mapping):
            raise TypeError(f"{where} must be a mapping, got {type(record).__name__}")
        for key, value in record.items():
            if not isinstance(key, str):
                raise TypeError(f"{where} has a non-str key {key!r}")
            _value_text(value, f"{where} field {key!r}")
        row: list[str] = []
        for column in checked:
            if column.key not in record:
                raise ValueError(f"{where} is missing column {column.key!r}")
            row.append(_value_text(record[column.key], f"{where} field {column.key!r}"))
        body.append(row)

    if sort_by is not None:
        position = [c.key for c in checked].index(sort_by)
        body.sort(key=lambda r: r[position])

    headers = [c.header if c.header is not None else c.key for c in checked]
    rendered_headers = tuple(
        _fit(_escape_tokens(text, style), c.max_width) for text, c in zip(headers, checked)
    )
    rendered_rows = tuple(
        tuple(
            _fit(_escape_tokens(text, style), c.max_width)
            for text, c in zip(row, checked)
        )
        for row in body
    )
    floor = _MIN_MARKDOWN_WIDTH if style == "markdown" else 1
    widths = tuple(
        max([floor, len(rendered_headers[i])] + [len(r[i]) for r in rendered_rows])
        for i in range(len(checked))
    )
    return AlignedTable(
        headers=rendered_headers,
        rows=rendered_rows,
        widths=widths,
        alignments=tuple(c.align for c in checked),
        style=style,
    )


def _ascii_lines(table: AlignedTable) -> list[str]:
    def line(cells: tuple[str, ...]) -> str:
        parts = [
            align_text(cell, width, align)
            for cell, width, align in zip(cells, table.widths, table.alignments)
        ]
        return "| " + " | ".join(parts) + " |"

    border = "+" + "+".join("-" * (w + 2) for w in table.widths) + "+"
    lines = [border, line(table.headers), border]
    lines.extend(line(row) for row in table.rows)
    lines.append(border)
    return lines


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _markdown_lines(table: AlignedTable) -> list[str]:
    def line(cells: tuple[str, ...]) -> str:
        parts = [
            align_text(cell, width, align)
            for cell, width, align in zip(cells, table.widths, table.alignments)
        ]
        return "| " + " | ".join(parts) + " |"

    rule = [
        _markdown_rule(width, align)
        for width, align in zip(table.widths, table.alignments)
    ]
    lines = [line(table.headers), "| " + " | ".join(rule) + " |"]
    lines.extend(line(row) for row in table.rows)
    return lines


def render_table(
    records: Iterable[Mapping[str, object]],
    columns: Iterable[Column],
    *,
    style: str = "ascii",
    sort_by: str | None = None,
) -> str:
    """Return the table for ``records`` as a string without a trailing newline."""
    table = build_table(records, columns, style=style, sort_by=sort_by)
    if table.style == "markdown":
        return "\n".join(_markdown_lines(table))
    return "\n".join(_ascii_lines(table))
