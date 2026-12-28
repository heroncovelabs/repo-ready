"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library (variant d28f-035).  :func:`format_table` takes a
sequence of mappings and renders one row per record:

- columns come from explicit :class:`Column` specs (or plain key strings), or
  default to the sorted union of all record keys, so output never depends on
  dict insertion order;
- cells may be ``str``, ``int``, ``float``, ``bool`` or ``None``; ``None`` and
  missing keys render as empty cells, booleans as ``true``/``false``;
- each line break or tab inside a cell becomes a single space;
- a column ``max_width`` truncates long cells, ending them with ``...`` when
  there is room for it;
- Markdown output escapes backslashes and pipes so cells cannot break the
  table; ASCII output is left verbatim.

Every column is padded to its widest cell and aligned left, right or center.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Column",
    "format_table",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported output styles.
STYLES = ("markdown", "ascii")

#: Marker appended to truncated cells when the column is wide enough.
ELLIPSIS = "..."

_MARKDOWN_MIN_RULE = 3


@dataclass(frozen=True)
class Column:
    """One table column: the record ``key`` to read and how to display it."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"column key must be a string, got {self.key!r}")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column header must be a string or None, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None and (
            isinstance(self.max_width, bool) or not isinstance(self.max_width, int)
        ):
            raise TypeError(f"column max_width must be an int or None, got {self.max_width!r}")
        if self.max_width is not None and self.max_width < 1:
            raise ValueError(f"column max_width must be at least 1, got {self.max_width}")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def format_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: str = "markdown",
) -> str:
    """Render ``records`` as a table in ``style``, one line per row plus rules.

    Returns ``""`` when there are no records and no explicit columns.  Raises
    :class:`TypeError` for malformed records or cell values and
    :class:`ValueError` for an unknown style, empty or duplicate columns.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        _validate_record(index, record)

    specs = _resolve_columns(records, columns)
    if not specs:
        return ""

    header = [_prepare(spec.title, spec, style) for spec in specs]
    body = [[_prepare(_cell_text(record.get(spec.key)), spec, style) for spec in specs] for record in records]
    widths = [max(len(cell) for cell in column) for column in zip(header, *body)]

    if style == "markdown":
        return _render_markdown(specs, widths, header, body)
    return _render_ascii(specs, widths, header, body)


def _validate_record(index: int, record: object) -> None:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
    for key, value in record.items():
        if not isinstance(key, str):
            raise TypeError(f"record {index} has non-string key {key!r}")
        if value is not None and not isinstance(value, (str, int, float)):
            raise TypeError(f"record {index} key {key!r} has unsupported value type {type(value).__name__}")


def _resolve_columns(
    records: Sequence[Mapping[str, object]], columns: Sequence[Column | str] | None
) -> list[Column]:
    if columns is None:
        return [Column(key) for key in sorted({key for record in records for key in record})]
    if isinstance(columns, str) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column or str")
    if not columns:
        raise ValueError("columns must not be empty")
    specs: list[Column] = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError(f"columns must be Column or str, got {type(column).__name__}")
        specs.append(column)
    keys = [spec.key for spec in specs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {', '.join(duplicates)}")
    return specs


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _prepare(text: str, spec: Column, style: str) -> str:
    """Flatten line breaks and tabs, truncate to the column limit, then escape."""
    text = " ".join(text.splitlines()).replace("\t", " ")
    if spec.max_width is not None and len(text) > spec.max_width:
        if spec.max_width > len(ELLIPSIS):
            text = text[: spec.max_width - len(ELLIPSIS)] + ELLIPSIS
        else:
            text = text[: spec.max_width]
    if style == "markdown":
        text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def _align(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _row(cells: list[str], specs: list[Column], widths: list[int]) -> str:
    aligned = (_align(cell, width, spec.align) for cell, spec, width in zip(cells, specs, widths))
    return "| " + " | ".join(aligned) + " |\n"


def _render_markdown(
    specs: list[Column], widths: list[int], header: list[str], body: list[list[str]]
) -> str:
    widths = [max(width, _MARKDOWN_MIN_RULE) for width in widths]
    rules = []
    for spec, width in zip(specs, widths):
        if spec.align == "right":
            rules.append("-" * (width - 1) + ":")
        elif spec.align == "center":
            rules.append(":" + "-" * (width - 2) + ":")
        else:
            rules.append("-" * width)
    lines = [_row(header, specs, widths), "| " + " | ".join(rules) + " |\n"]
    lines.extend(_row(cells, specs, widths) for cells in body)
    return "".join(lines)


def _render_ascii(
    specs: list[Column], widths: list[int], header: list[str], body: list[list[str]]
) -> str:
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+\n"
    lines = [border, _row(header, specs, widths), border]
    lines.extend(_row(cells, specs, widths) for cells in body)
    if body:
        lines.append(border)
    return "".join(lines)
