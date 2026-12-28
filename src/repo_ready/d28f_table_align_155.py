"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library (variant d28f-155).  :func:`render_table` takes an
iterable of mappings (the records) and a list of columns, each either a column
key or a :class:`Column` describing its header, alignment and maximum width.

- Cell values may be ``str``, ``int``, finite ``float``, ``bool`` or ``None``;
  anything else is rejected.  ``None`` and missing keys render as ``missing``.
- Line breaks and tabs inside a cell collapse to single spaces.
- Cells and headers longer than a column's ``max_width`` are truncated and end
  in ``...`` (or are hard cut when the width is too small for the ellipsis).
- Markdown cells escape backslashes and pipes after truncation, so an escape
  sequence is never cut in half.
- Without explicit columns, the sorted union of all record keys is used.
  Rows keep their input order unless ``sort_by`` names a column; sorting is
  stable, with numbers first, then text, then missing values.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "escape_markdown_cell",
    "render_table",
    "truncate_cell",
]

Align = Literal["left", "right", "center"]
Style = Literal["markdown", "ascii"]
CellValue = Union[str, int, float, bool, None]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("markdown", "ascii")

ELLIPSIS = "..."
#: Markdown needs at least three dashes in each separator cell.
_MARKDOWN_MIN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """One table column; ``header`` defaults to ``key``."""

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.header is not None and not isinstance(self.header, str):
            raise ValueError(f"column header must be a string or None, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None and (
            isinstance(self.max_width, bool)
            or not isinstance(self.max_width, int)
            or self.max_width < 1
        ):
            raise ValueError(f"column max_width must be a positive integer or None, got {self.max_width!r}")

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def truncate_cell(text: str, max_width: int | None) -> str:
    """Shorten ``text`` to at most ``max_width`` characters."""
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def escape_markdown_cell(text: str) -> str:
    """Escape characters that would break a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_table(
    records: Iterable[Mapping[str, CellValue]],
    columns: Sequence[Column | str] | None = None,
    *,
    style: Style = "markdown",
    sort_by: str | None = None,
    missing: str = "",
) -> str:
    """Render ``records`` as a table; every line ends with a newline.

    Returns ``""`` when columns are inferred from no records.  Raises
    :class:`TypeError` for malformed records or cell values and
    :class:`ValueError` for invalid options.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(missing, str):
        raise ValueError(f"missing must be a string, got {missing!r}")
    rows = _validate_records(records)
    resolved = _infer_columns(rows) if columns is None else _resolve_columns(columns)
    if not resolved:
        return ""
    if sort_by is not None:
        if sort_by not in {column.key for column in resolved}:
            raise ValueError(f"sort_by must name a column, got {sort_by!r}")
        rows = sorted(rows, key=lambda row: _sort_key(row.get(sort_by)))

    escape = escape_markdown_cell if style == "markdown" else _identity
    headers = [escape(truncate_cell(_clean(column.title), column.max_width)) for column in resolved]
    body = [
        [
            escape(truncate_cell(_format_value(row.get(column.key), missing), column.max_width))
            for column in resolved
        ]
        for row in rows
    ]
    min_width = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [
        max([min_width, len(headers[index])] + [len(cells[index]) for cells in body])
        for index in range(len(resolved))
    ]
    if style == "markdown":
        return _render_markdown(resolved, widths, headers, body)
    return _render_ascii(resolved, widths, headers, body)


def _identity(text: str) -> str:
    return text


def _validate_records(records: Iterable[Mapping[str, CellValue]]) -> list[Mapping[str, CellValue]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(f"records must be an iterable of mappings, got {type(records).__name__}")
    rows = list(records)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(row).__name__}")
        for key, value in row.items():
            if not isinstance(key, str):
                raise TypeError(f"record {index} has a non-string key {key!r}")
            _check_value(value, f"record {index} key {key!r}")
    return rows


def _check_value(value: object, where: str) -> None:
    if value is not None and not isinstance(value, (str, int, float)):
        raise TypeError(f"{where} has unsupported value type {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where} has a non-finite float {value!r}")


def _infer_columns(rows: list[Mapping[str, CellValue]]) -> list[Column]:
    return [Column(key) for key in sorted({key for row in rows for key in row})]


def _resolve_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError(f"columns must be a sequence, got {type(columns).__name__}")
    if not columns:
        raise ValueError("columns must not be empty")
    resolved: list[Column] = []
    seen: set[str] = set()
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError(f"column must be a Column or string, got {type(column).__name__}")
        if column.key in seen:
            raise ValueError(f"duplicate column key {column.key!r}")
        seen.add(column.key)
        resolved.append(column)
    return resolved


def _clean(text: str) -> str:
    return " ".join(text.replace("\t", " ").splitlines()) if text else text


def _format_value(value: CellValue, missing: str) -> str:
    if value is None:
        return _clean(missing)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return _clean(str(value))


def _sort_key(value: CellValue) -> tuple[int, float, str]:
    if value is None:
        return (2, 0.0, "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value), "")
    return (1, 0.0, _format_value(value, ""))


def _pad(text: str, width: int, align: str) -> str:
    extra = width - len(text)
    if align == "right":
        return " " * extra + text
    if align == "center":
        left = extra // 2
        return " " * left + text + " " * (extra - left)
    return text + " " * extra


def _line(cells: list[str], columns: list[Column], widths: list[int]) -> str:
    padded = [_pad(cell, width, column.align) for cell, column, width in zip(cells, columns, widths)]
    return "| " + " | ".join(padded) + " |\n"


def _markdown_rule(align: str, width: int) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _render_markdown(
    columns: list[Column], widths: list[int], headers: list[str], body: list[list[str]]
) -> str:
    rule = "| " + " | ".join(_markdown_rule(c.align, w) for c, w in zip(columns, widths)) + " |\n"
    return _line(headers, columns, widths) + rule + "".join(_line(cells, columns, widths) for cells in body)


def _render_ascii(
    columns: list[Column], widths: list[int], headers: list[str], body: list[list[str]]
) -> str:
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+\n"
    lines = [border, _line(headers, columns, widths), border]
    if body:
        lines.extend(_line(cells, columns, widths) for cells in body)
        lines.append(border)
    return "".join(lines)
