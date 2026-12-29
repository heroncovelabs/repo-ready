"""Deterministic ASCII and Markdown table rendering (variant d29a-065).

``render_table`` turns a sequence of mapping records into a text table.  Each
:class:`Column` selects one record key, sets its header, alignment and an
optional maximum display width.  Cells are validated before rendering:

* accepted values are ``str``, ``int``, ``bool``, finite ``float`` and ``None``
  (``None`` renders as an empty cell); anything else raises ``TypeError``;
* records must be mappings with ``str`` keys, must contain every column key and
  must not contain unknown keys (``ValueError``).

Control characters (including newlines and tabs) are replaced by a single
space so every row stays on one line.  In Markdown style ``\\`` and ``|`` are
backslash-escaped.  Text wider than a column's ``max_width`` is cut and ends
with ``...`` when the limit allows room for it; escape sequences are never
split.  Rows keep their input order unless ``sort_by`` names column keys, in
which case a stable sort on the sanitized cell text is applied.

Identical input always yields identical output.  Only the standard library is
used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "CellValue",
    "Column",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["markdown", "ascii"]
CellValue = Union[str, int, float, bool, None]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("markdown", "ascii")
ELLIPSIS = "..."

_MARKDOWN_MIN_WIDTH = 3
_CONTROL_TABLE = {code: " " for code in range(32)}
_CONTROL_TABLE[127] = " "


@dataclass(frozen=True)
class Column:
    """One output column: record ``key``, column ``header`` and layout options."""

    key: str
    header: str
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("Column.key must be a str")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if not isinstance(self.header, str):
            raise TypeError("Column.header must be a str")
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


def render_table(
    records: Sequence[Mapping[str, CellValue]],
    columns: Sequence[Column],
    *,
    style: Style = "markdown",
    sort_by: Sequence[str] | None = None,
) -> str:
    """Render ``records`` as a table with one line per row and no trailing newline.

    ``records`` may be empty, in which case only the header is rendered.
    ``columns`` must be non-empty and have unique keys.  ``sort_by`` is ``None``
    (keep input order) or a non-empty sequence of column keys to sort by.
    """
    cols = _check_columns(columns)
    if not isinstance(style, str):
        raise TypeError("style must be a str")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    rows = _check_records(records, cols)
    sort_keys = _check_sort_by(sort_by, cols)

    if sort_keys:
        index_of = {col.key: i for i, col in enumerate(cols)}
        rows.sort(key=lambda raw: tuple(raw[index_of[k]] for k in sort_keys))

    markdown = style == "markdown"
    headers = [_sanitize(col.header) for col in cols]
    header_tokens = [_tokens(text, markdown) for text in headers]
    cell_tokens = [
        [_tokens(raw[i], markdown) for i in range(len(cols))] for raw in rows
    ]

    widths: list[int] = []
    for i, col in enumerate(cols):
        head = _fit(header_tokens[i], col.max_width)
        width = len(head)
        for row in cell_tokens:
            width = max(width, len(_fit(row[i], col.max_width)))
        if markdown:
            width = max(width, _MARKDOWN_MIN_WIDTH)
        widths.append(width)

    def line(fitted: list[str], aligns: list[str]) -> str:
        return "| " + " | ".join(
            _pad(text, widths[i], aligns[i]) for i, text in enumerate(fitted)
        ) + " |"

    col_aligns = [col.align for col in cols]
    head_fitted = [_fit(header_tokens[i], cols[i].max_width) for i in range(len(cols))]
    out: list[str] = []

    if markdown:
        out.append(line(head_fitted, ["center"] * len(cols)))
        out.append(
            "| " + " | ".join(_separator(widths[i], col_aligns[i]) for i in range(len(cols))) + " |"
        )
        for row in cell_tokens:
            fitted = [_fit(row[i], cols[i].max_width) for i in range(len(cols))]
            out.append(line(fitted, col_aligns))
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        out.append(border)
        out.append(line(head_fitted, ["center"] * len(cols)))
        out.append(border)
        for row in cell_tokens:
            fitted = [_fit(row[i], cols[i].max_width) for i in range(len(cols))]
            out.append(line(fitted, col_aligns))
        out.append(border)

    return "\n".join(out)


def _check_columns(columns: object) -> list[Column]:
    if isinstance(columns, (str, bytes, bytearray)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    cols = list(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError("columns must contain only Column instances")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _check_records(records: object, cols: list[Column]) -> list[list[str]]:
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    keys = {col.key for col in cols}
    rows: list[list[str]] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {position} must be a mapping")
        for name in record:
            if not isinstance(name, str):
                raise TypeError(f"record {position} has a non-str key")
            if name not in keys:
                raise ValueError(f"record {position} has unknown key {name!r}")
        missing = [col.key for col in cols if col.key not in record]
        if missing:
            raise ValueError(f"record {position} is missing keys: {missing}")
        rows.append([_cell_text(record[col.key], position, col.key) for col in cols])
    return rows


def _check_sort_by(sort_by: object, cols: list[Column]) -> list[str] | None:
    if sort_by is None:
        return None
    if isinstance(sort_by, (str, bytes, bytearray)) or not isinstance(sort_by, Sequence):
        raise TypeError("sort_by must be None or a sequence of column keys")
    keys = [k for k in sort_by]
    if not keys:
        raise ValueError("sort_by must not be empty; pass None to keep input order")
    known = {col.key for col in cols}
    for key in keys:
        if not isinstance(key, str):
            raise TypeError("sort_by entries must be str")
        if key not in known:
            raise ValueError(f"sort_by names unknown column {key!r}")
    return keys


def _cell_text(value: object, position: int, key: str) -> str:
    """Return the sanitized, unescaped text of one cell after type validation."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"record {position} key {key!r} is not a finite float")
        return repr(value)
    if isinstance(value, str):
        return _sanitize(value)
    raise TypeError(
        f"record {position} key {key!r} has unsupported type {type(value).__name__}"
    )


def _sanitize(text: str) -> str:
    return text.translate(_CONTROL_TABLE)


def _tokens(text: str, markdown: bool) -> list[str]:
    """Split text into one display token per character, escaping if Markdown."""
    if not markdown:
        return list(text)
    out: list[str] = []
    for ch in text:
        if ch in ("\\", "|"):
            out.append("\\" + ch)
        else:
            out.append(ch)
    return out


def _fit(tokens: list[str], max_width: int | None) -> str:
    """Join tokens, truncating to ``max_width`` display characters if needed."""
    text = "".join(tokens)
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        budget = max_width
        suffix = ""
    else:
        budget = max_width - len(ELLIPSIS)
        suffix = ELLIPSIS
    kept: list[str] = []
    used = 0
    for tok in tokens:
        if used + len(tok) > budget:
            break
        kept.append(tok)
        used += len(tok)
    return "".join(kept) + suffix


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _separator(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)
