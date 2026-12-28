"""Deterministic ASCII/Markdown table formatting (variant d28f-015).

Records are mappings of column key to scalar value. Columns are rendered in
the order given, or in sorted key order when inferred, and rows keep their
input order, so identical input always yields identical output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

Align = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]
Scalar = str | int | float | bool | None

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."
_MARKDOWN_MIN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """A table column: record key, display header, alignment and width cap."""

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column {self.key!r}: header must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column {self.key!r}: align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"column {self.key!r}: max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError(f"column {self.key!r}: max_width must be >= 1, got {self.max_width}")

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def truncate(text: str, max_width: int | None) -> str:
    """Cut ``text`` to ``max_width`` characters, marking the cut with an ellipsis."""
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def escape_cell(text: str, style: Style) -> str:
    """Flatten whitespace control characters and escape Markdown table syntax."""
    flat = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    if style == "markdown":
        flat = flat.replace("\\", "\\\\").replace("|", "\\|")
    return flat


def _stringify(value: object, key: str, row: int) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(f"record {row}: value for {key!r} must be a scalar, got {type(value).__name__}")


def _validate_records(records: object) -> list[Mapping[str, Scalar]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index}: expected a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index}: keys must be strings, got {key!r}")
    return list(records)


def _resolve_columns(
    records: list[Mapping[str, Scalar]], columns: Sequence[Column | str] | None
) -> list[Column]:
    if columns is None:
        return [Column(key) for key in sorted({key for record in records for key in record})]
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column or str")
    resolved: list[Column] = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError(f"columns must contain Column or str, got {type(column).__name__}")
        resolved.append(column)
    keys = [column.key for column in resolved]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {duplicates}")
    return resolved


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def format_table(
    records: Sequence[Mapping[str, Scalar]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: Style = "ascii",
    allow_missing: bool = False,
) -> str:
    """Render ``records`` as an ASCII or Markdown table.

    Missing keys raise ``ValueError`` unless ``allow_missing`` is set, in which
    case they render as empty cells. ``max_width`` caps the visible text;
    Markdown escapes are added after truncation so they are never cut in half.
    Returns ``""`` when there are no columns.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    rows = _validate_records(records)
    cols = _resolve_columns(rows, columns)
    if not cols:
        return ""

    def cell(text: str, column: Column) -> str:
        return escape_cell(truncate(escape_cell(text, "ascii"), column.max_width), style)

    header = [cell(column.title, column) for column in cols]
    body: list[list[str]] = []
    for index, record in enumerate(rows):
        line: list[str] = []
        for column in cols:
            if column.key not in record and not allow_missing:
                raise ValueError(f"record {index}: missing key {column.key!r}")
            line.append(cell(_stringify(record.get(column.key), column.key, index), column))
        body.append(line)

    minimum = _MARKDOWN_MIN_WIDTH if style == "markdown" else 0
    widths = [
        max([minimum, len(header[i])] + [len(line[i]) for line in body]) for i in range(len(cols))
    ]

    def render_row(cells: list[str]) -> str:
        padded = [_pad(text, widths[i], cols[i].align) for i, text in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        rule = "| " + " | ".join(_markdown_rule(w, c.align) for w, c in zip(widths, cols)) + " |"
        return "\n".join([render_row(header), rule] + [render_row(line) for line in body])

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [border, render_row(header), border]
    if body:
        lines.extend(render_row(line) for line in body)
        lines.append(border)
    return "\n".join(lines)
