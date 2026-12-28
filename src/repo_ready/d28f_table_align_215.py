"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`render_table` takes an iterable of mappings
(records) and a sequence of :class:`Column` specs and returns the table as a
string ending in a newline.

- Cell values may be ``str``, ``int``, ``float``, ``bool`` or ``None``;
  ``None`` and missing keys render as empty cells.
- Line breaks and other control characters are replaced by spaces, so every
  record occupies exactly one line.
- ``Column.max_width`` truncates the cell text, ending it with ``ellipsis``.
- In ``"markdown"`` style, backslashes and pipes are escaped after truncation.
- Columns are padded to a common width and aligned left, right or center;
  Markdown tables also encode the alignment in the separator row.

When ``columns`` is omitted, one left-aligned column is inferred per record
key, in sorted order.  ``sort_by`` orders rows by the rendered text of the
named columns (stable for ties), so the output never depends on dict order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "render_table",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported table styles.
STYLES = ("ascii", "markdown")

_CellValue = str | int | float | bool | None


@dataclass(frozen=True)
class Column:
    """A table column: the record ``key`` to read and how to display it."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise ValueError(f"column {self.key!r}: header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column {self.key!r}: align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None and (
            isinstance(self.max_width, bool) or not isinstance(self.max_width, int) or self.max_width < 1
        ):
            raise ValueError(f"column {self.key!r}: max_width must be a positive integer or None")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def render_table(
    records: Iterable[Mapping[str, _CellValue]],
    columns: Sequence[Column] | None = None,
    *,
    style: str = "markdown",
    sort_by: Sequence[str] = (),
    ellipsis: str = "...",
) -> str:
    """Render ``records`` as an aligned table in the given ``style``.

    Returns ``""`` when ``columns`` is omitted and there are no records to
    infer columns from.  Raises :class:`TypeError` for non-mapping records or
    unsupported cell values, and :class:`ValueError` for invalid options.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(ellipsis, str) or _clean(ellipsis) != ellipsis:
        raise ValueError("ellipsis must be a string without control characters")

    rows = [_validate_record(index, record) for index, record in enumerate(records)]
    columns = _infer_columns(rows) if columns is None else _validate_columns(columns)
    if not columns:
        return ""

    keys = [column.key for column in columns]
    for key in sort_by:
        if key not in keys:
            raise ValueError(f"sort_by key {key!r} is not a table column")

    escape = style == "markdown"
    headers = [_format(column.title, None, ellipsis, escape) for column in columns]
    cells = [
        [_format(_text(row.get(column.key)), column.max_width, ellipsis, escape) for column in columns]
        for row in rows
    ]
    if sort_by:
        positions = [keys.index(key) for key in sort_by]
        cells.sort(key=lambda line: [line[position] for position in positions])

    minimum = 3 if style == "markdown" else 1
    widths = [max([minimum, len(header), *(len(line[i]) for line in cells)]) for i, header in enumerate(headers)]
    if style == "markdown":
        return _render_markdown(columns, widths, headers, cells)
    return _render_ascii(columns, widths, headers, cells)


def _validate_record(index: int, record: object) -> Mapping[str, _CellValue]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
    for key, value in record.items():
        if not isinstance(key, str):
            raise TypeError(f"record {index}: keys must be strings, got {key!r}")
        if value is not None and not isinstance(value, (str, int, float)):
            raise TypeError(f"record {index}: unsupported value type {type(value).__name__} for key {key!r}")
    return record


def _validate_columns(columns: Sequence[Column]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    if not columns:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must contain Column instances, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
    return list(columns)


def _infer_columns(rows: Sequence[Mapping[str, _CellValue]]) -> list[Column]:
    return [Column(key) for key in sorted({key for row in rows for key in row})]


def _text(value: _CellValue) -> str:
    return "" if value is None else str(value)


def _clean(text: str) -> str:
    return "".join(" " if not char.isprintable() else char for char in text)


def _format(text: str, max_width: int | None, ellipsis: str, escape: bool) -> str:
    text = _clean(text)
    if max_width is not None and len(text) > max_width:
        if max_width <= len(ellipsis):
            text = text[:max_width]
        else:
            text = text[: max_width - len(ellipsis)] + ellipsis
    if escape:
        text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _line(columns: Sequence[Column], widths: Sequence[int], texts: Sequence[str]) -> str:
    padded = (_pad(text, width, column.align) for column, width, text in zip(columns, widths, texts))
    return "| " + " | ".join(padded) + " |"


def _render_markdown(
    columns: Sequence[Column], widths: Sequence[int], headers: Sequence[str], cells: Sequence[Sequence[str]]
) -> str:
    rules = []
    for column, width in zip(columns, widths):
        if column.align == "right":
            rules.append("-" * (width - 1) + ":")
        elif column.align == "center":
            rules.append(":" + "-" * (width - 2) + ":")
        else:
            rules.append("-" * width)
    lines = [_line(columns, widths, headers), "| " + " | ".join(rules) + " |"]
    lines.extend(_line(columns, widths, line) for line in cells)
    return "\n".join(lines) + "\n"


def _render_ascii(
    columns: Sequence[Column], widths: Sequence[int], headers: Sequence[str], cells: Sequence[Sequence[str]]
) -> str:
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, _line(columns, widths, headers), border]
    if cells:
        lines.extend(_line(columns, widths, line) for line in cells)
        lines.append(border)
    return "\n".join(lines) + "\n"
