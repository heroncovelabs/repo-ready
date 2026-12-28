"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`format_table` takes an iterable of mappings
(the records) and an optional sequence of columns, each a :class:`Column` or
a plain key string.  When no columns are given they are inferred from the
record keys in first-seen order.

Cells are rendered as follows:

- ``None`` and missing keys become ``placeholder`` (empty by default);
- ``bool`` values become ``true`` / ``false``; other ``str``, ``int`` and
  ``float`` values use ``str()``; any other type is rejected;
- line breaks and tabs collapse into single spaces;
- text longer than a column's ``max_width`` is cut and ends with ``...``;
- in Markdown, backslashes and pipes are escaped after truncation.

Rows keep the input order and columns keep the given (or first-seen) order,
so the same input always yields the same text.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "format_table",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported output styles.
STYLES = ("markdown", "ascii")

ELLIPSIS = "..."

# Markdown needs at least three dashes per separator cell.
_MIN_WIDTH = 3

_LINE_BREAKS = str.maketrans({"\r": " ", "\n": " ", "\t": " "})


@dataclass(frozen=True)
class Column:
    """One output column: record ``key``, header ``title``, alignment and width cap."""

    key: str
    title: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.title is not None and not isinstance(self.title, str):
            raise ValueError(f"column title must be a string or None, got {self.title!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None and (
            isinstance(self.max_width, bool)
            or not isinstance(self.max_width, int)
            or self.max_width < len(ELLIPSIS)
        ):
            raise ValueError(
                f"column max_width must be an int >= {len(ELLIPSIS)} or None, got {self.max_width!r}"
            )

    @property
    def header(self) -> str:
        """The header text: ``title`` when set, otherwise ``key``."""
        return self.key if self.title is None else self.title


def format_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: str = "markdown",
    placeholder: str = "",
) -> str:
    """Render ``records`` as a table in ``style`` and return it with a trailing newline.

    Returns an empty string when there are no columns to show.  Raises
    :class:`ValueError` for malformed records, columns or options.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(placeholder, str):
        raise ValueError(f"placeholder must be a string, got {placeholder!r}")
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of mappings")

    rows = list(records)
    for index, record in enumerate(rows):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise ValueError(f"record {index} has a non-string key {key!r}")

    cols = _infer_columns(rows) if columns is None else _normalise_columns(columns)
    if not cols:
        return ""

    markdown = style == "markdown"
    header = [_render_text(col.header, col, markdown) for col in cols]
    body = [
        [_render_text(_cell_text(row.get(col.key), placeholder, col.key), col, markdown) for col in cols]
        for row in rows
    ]
    widths = [
        max([_MIN_WIDTH, len(header[i]), *(len(line[i]) for line in body)]) for i in range(len(cols))
    ]

    if markdown:
        lines = [
            _row(header, cols, widths),
            "| " + " | ".join(_markdown_rule(col.align, w) for col, w in zip(cols, widths)) + " |",
            *(_row(line, cols, widths) for line in body),
        ]
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, _row(header, cols, widths), border]
        if body:
            lines.extend(_row(line, cols, widths) for line in body)
            lines.append(border)
    return "\n".join(lines) + "\n"


def _infer_columns(rows: list[Mapping[str, object]]) -> list[Column]:
    keys: dict[str, None] = {}
    for row in rows:
        keys.update(dict.fromkeys(row))
    return [Column(key) for key in keys]


def _normalise_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise ValueError("columns must be a sequence of Column objects or key strings")
    cols: list[Column] = []
    seen: set[str] = set()
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise ValueError(f"column must be a Column or a string, got {column!r}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
        cols.append(column)
    return cols


def _cell_text(value: object, placeholder: str, key: str) -> str:
    if value is None:
        return placeholder
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise ValueError(f"unsupported value for {key!r}: {type(value).__name__}")


def _render_text(text: str, column: Column, markdown: bool) -> str:
    text = text.translate(_LINE_BREAKS)
    if column.max_width is not None and len(text) > column.max_width:
        text = text[: column.max_width - len(ELLIPSIS)] + ELLIPSIS
    if markdown:
        text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _row(cells: list[str], cols: list[Column], widths: list[int]) -> str:
    padded = (_pad(cell, w, col.align) for cell, col, w in zip(cells, cols, widths))
    return "| " + " | ".join(padded) + " |"


def _markdown_rule(align: str, width: int) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
