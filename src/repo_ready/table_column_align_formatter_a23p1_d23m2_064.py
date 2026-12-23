"""Deterministic fixed-width ASCII and Markdown table formatting.

Rows are rendered with every column padded to its widest cell (minimum width
3). Each column has an alignment: ``"left"``, ``"right"`` or ``"auto"``.
``"auto"`` right-aligns a column whose non-empty cells are all numeric
(int, float, or a string holding a plain decimal number) and left-aligns
every other column. Output has no trailing newline.

Formats:
    ``"ascii"``    -- bordered grid with ``+---+`` separator lines.
    ``"markdown"`` -- pipe table with ``:---`` / ``---:`` alignment markers.
                      ``|`` characters inside cells are escaped as ``\\|``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Final, Union

Cell = Union[str, int, float]

FORMAT_ASCII: Final = "ascii"
FORMAT_MARKDOWN: Final = "markdown"
ALIGN_AUTO: Final = "auto"
ALIGN_LEFT: Final = "left"
ALIGN_RIGHT: Final = "right"

_FORMATS: Final = (FORMAT_ASCII, FORMAT_MARKDOWN)
_ALIGNMENTS: Final = (ALIGN_AUTO, ALIGN_LEFT, ALIGN_RIGHT)
_MIN_WIDTH: Final = 3
_NUMERIC_RE: Final = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _is_numeric(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        return _NUMERIC_RE.fullmatch(value.strip()) is not None
    return False


def _column_is_numeric(values: Sequence[object]) -> bool:
    considered = [v for v in values if not (isinstance(v, str) and v.strip() == "")]
    return bool(considered) and all(_is_numeric(v) for v in considered)


def _check_line_free(text: str, where: str) -> None:
    if "\n" in text or "\r" in text:
        raise ValueError(f"{where} must not contain line breaks")


def _headers(headers: object) -> list[str]:
    if isinstance(headers, (str, bytes)) or not isinstance(headers, Iterable):
        raise TypeError("headers must be a sequence of str")
    items = list(headers)
    if not items:
        raise ValueError("headers must not be empty")
    for index, header in enumerate(items):
        if not isinstance(header, str):
            raise TypeError(f"header {index} must be str, got {type(header).__name__}")
        _check_line_free(header, f"header {index}")
    return items


def _cell_text(value: object, row: int, col: int) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TypeError(
            f"cell ({row},{col}) must be str, int or float, got {type(value).__name__}"
        )
    text = str(value)
    _check_line_free(text, f"cell ({row},{col})")
    return text


def _requested_alignments(alignments: object, ncols: int) -> list[str]:
    if alignments is None:
        return [ALIGN_AUTO] * ncols
    if isinstance(alignments, (str, bytes)) or not isinstance(alignments, Iterable):
        raise TypeError("alignments must be a sequence of 'auto', 'left' or 'right'")
    items = list(alignments)
    if len(items) != ncols:
        raise ValueError(f"alignments has {len(items)} entries, expected {ncols}")
    for index, item in enumerate(items):
        if item not in _ALIGNMENTS:
            raise ValueError(
                f"alignment {index} must be one of 'auto', 'left', 'right'; got {item!r}"
            )
    return list(items)


def _justify(text: str, width: int, align: str) -> str:
    return text.rjust(width) if align == ALIGN_RIGHT else text.ljust(width)


def _row_line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _ascii_rule(widths: Sequence[int]) -> str:
    return "+" + "+".join("-" * (w + 2) for w in widths) + "+"


def _markdown_rule(widths: Sequence[int], aligns: Sequence[str]) -> str:
    parts = []
    for width, align in zip(widths, aligns):
        if align == ALIGN_RIGHT:
            parts.append("-" * (width - 1) + ":")
        else:
            parts.append(":" + "-" * (width - 1))
    return _row_line(parts)


def format_table(
    headers: Sequence[str],
    rows: Iterable[Sequence[Cell]],
    *,
    output_format: str = FORMAT_ASCII,
    alignments: Sequence[str] | None = None,
) -> str:
    """Render ``rows`` under ``headers`` as a fixed-width ASCII or Markdown table.

    Args:
        headers: Non-empty sequence of column header strings.
        rows: Iterable of rows; every row must have exactly ``len(headers)`` cells.
            Cells must be ``str``, ``int`` or ``float`` (``bool`` is rejected).
        output_format: ``"ascii"`` or ``"markdown"``.
        alignments: Optional per-column ``"auto"``, ``"left"`` or ``"right"``.
            ``None`` means ``"auto"`` for every column.

    Returns:
        The table as a single string with lines joined by ``"\\n"``.

    Raises:
        TypeError: On a wrongly typed header, cell, row, or alignments argument.
        ValueError: On an unknown format, empty headers, ragged rows, invalid
            alignments, or cells/headers containing line breaks.
    """
    if output_format not in _FORMATS:
        raise ValueError(f"output_format must be 'ascii' or 'markdown', got {output_format!r}")

    header_texts = _headers(headers)
    ncols = len(header_texts)
    requested = _requested_alignments(alignments, ncols)

    raw_rows: list[list[object]] = []
    for row_index, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not isinstance(row, Iterable):
            raise TypeError(f"row {row_index} must be a sequence of cells")
        cells = list(row)
        if len(cells) != ncols:
            raise ValueError(f"row {row_index} has {len(cells)} cells, expected {ncols}")
        raw_rows.append(cells)

    aligns: list[str] = []
    for col, req in enumerate(requested):
        if req == ALIGN_AUTO:
            numeric = _column_is_numeric([row[col] for row in raw_rows])
            aligns.append(ALIGN_RIGHT if numeric else ALIGN_LEFT)
        else:
            aligns.append(req)

    texts = [
        [_cell_text(value, row_index, col) for col, value in enumerate(row)]
        for row_index, row in enumerate(raw_rows)
    ]
    if output_format == FORMAT_MARKDOWN:
        header_texts = [h.replace("|", "\\|") for h in header_texts]
        texts = [[t.replace("|", "\\|") for t in row] for row in texts]

    widths = [
        max([_MIN_WIDTH, len(header_texts[col])] + [len(row[col]) for row in texts])
        for col in range(ncols)
    ]

    header_line = _row_line(
        [_justify(header_texts[c], widths[c], aligns[c]) for c in range(ncols)]
    )
    body_lines = [
        _row_line([_justify(row[c], widths[c], aligns[c]) for c in range(ncols)])
        for row in texts
    ]

    if output_format == FORMAT_ASCII:
        rule = _ascii_rule(widths)
        lines = [rule, header_line, rule, *body_lines, rule]
    else:
        lines = [header_line, _markdown_rule(widths, aligns), *body_lines]
    return "\n".join(lines)
