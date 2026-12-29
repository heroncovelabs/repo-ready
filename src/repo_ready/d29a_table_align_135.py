"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d29a-135, ``table_align``).

:func:`render_table` takes records as mappings whose keys match the
``key`` of each :class:`Column`, and returns the table as a string:

- ``fmt="markdown"``: a GitHub-flavoured pipe table with alignment markers.
  ``|`` and ``\\`` are backslash-escaped and control characters become spaces,
  so every record stays on one line.  Non-ASCII text is kept as written.
- ``fmt="ascii"``: a grid table made of ``+``, ``-``, ``|`` and spaces.  The
  output is pure ASCII: backslashes and non-ASCII characters are escaped
  (``\\\\``, ``\\uXXXX``, ``\\UXXXXXXXX``), and control characters become
  ``\\n``, ``\\r``, ``\\t`` or ``\\xNN``.

Cell values may be ``None`` (rendered empty), ``bool`` (``true``/``false``),
``int``, finite ``float`` (``repr``) or ``str``.  Any other type, a non-finite
float, an unknown or missing record key, or a bad column is rejected with
``TypeError`` or ``ValueError``.

A column can be truncated with ``max_width``: text longer than that is cut and
ends with ``...`` when there is room for it (widths of 1 to 3 are cut without
an ellipsis).  Truncation never splits an escape sequence.

Rows keep their input order unless ``sort_by`` names a column.  Sorting is
stable and type-aware: ``None`` first, then booleans, numbers (compared
numerically) and strings (compared lexically).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALIGNMENTS",
    "FORMATS",
    "Column",
    "render_table",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported output formats.
FORMATS = ("markdown", "ascii")

_MARKDOWN_MIN_WIDTH = 3
_ELLIPSIS = "..."
_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` names the record field, ``header`` defaults to ``key``,
    ``align`` is one of :data:`ALIGNMENTS` and ``max_width`` (``None`` for no
    limit, otherwise an int of at least 1) truncates long cells and headers.
    """

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"column key must be str, not {type(self.key).__name__}")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(
                f"column header must be str or None, not {type(self.header).__name__}"
            )
        if not isinstance(self.align, str):
            raise TypeError(f"column align must be str, not {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, not {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(
                    "column max_width must be int or None, "
                    f"not {type(self.max_width).__name__}"
                )
            if self.max_width < 1:
                raise ValueError(f"column max_width must be at least 1, not {self.max_width}")


def render_table(
    records: Iterable[Mapping[str, Any]],
    columns: list[Column] | tuple[Column, ...],
    *,
    fmt: str = "markdown",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with one row per record.

    ``columns`` is a non-empty list or tuple of :class:`Column` with unique
    keys.  ``fmt`` is one of :data:`FORMATS`.  ``sort_by`` optionally names a
    column whose values order the rows (stable sort).  Empty ``records`` still
    produce the header.  Returns the table without a trailing newline.
    """
    cols = _check_columns(columns)
    if not isinstance(fmt, str):
        raise TypeError(f"fmt must be str, not {type(fmt).__name__}")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, not {fmt!r}")
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError(f"sort_by must be str or None, not {type(sort_by).__name__}")
        if sort_by not in {c.key for c in cols}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
    rows = _check_records(records, cols)

    if sort_by is not None:
        rows.sort(key=lambda row: _sort_key(row[sort_by]))

    headers = [c.header if c.header is not None else c.key for c in cols]
    cells: list[list[str]] = []
    for row in rows:
        cells.append(
            [
                _render_text(_value_text(row[c.key]), fmt, c.max_width)
                for c in cols
            ]
        )
    head = [_render_text(h, fmt, c.max_width) for h, c in zip(headers, cols)]

    widths = [len(h) for h in head]
    for line in cells:
        for i, text in enumerate(line):
            widths[i] = max(widths[i], len(text))
    if fmt == "markdown":
        widths = [max(w, _MARKDOWN_MIN_WIDTH) for w in widths]

    if fmt == "markdown":
        return _markdown(head, cells, cols, widths)
    return _ascii(head, cells, cols, widths)


# ---------------------------------------------------------------- validation


def _check_columns(columns: Any) -> list[Column]:
    if not isinstance(columns, (list, tuple)):
        raise TypeError(f"columns must be a list or tuple, not {type(columns).__name__}")
    if not columns:
        raise ValueError("columns must not be empty")
    seen: set[str] = set()
    for col in columns:
        if not isinstance(col, Column):
            raise TypeError(f"each column must be a Column, not {type(col).__name__}")
        # Re-validate in case a Column was mutated through object.__setattr__.
        col.__post_init__()
        if col.key in seen:
            raise ValueError(f"duplicate column key {col.key!r}")
        seen.add(col.key)
    return list(columns)


def _check_records(records: Any, cols: list[Column]) -> list[dict[str, Any]]:
    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(f"records must be an iterable of mappings, not {type(records).__name__}")
    keys = {c.key for c in cols}
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, not {type(record).__name__}")
        for name in record:
            if not isinstance(name, str):
                raise TypeError(f"record {index} key must be str, not {type(name).__name__}")
        unknown = sorted(k for k in record if k not in keys)
        if unknown:
            raise ValueError(f"record {index} has unknown keys {unknown}")
        missing = [c.key for c in cols if c.key not in record]
        if missing:
            raise ValueError(f"record {index} is missing keys {missing}")
        for c in cols:
            _value_text(record[c.key], index=index, key=c.key)  # validates the type
        rows.append(dict(record))
    return rows


def _value_text(value: Any, index: int | None = None, key: str | None = None) -> str:
    where = "" if index is None else f" (record {index}, key {key!r})"
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # int exceeds the interpreter's digit limit
            raise ValueError(f"integer value too large to render{where}") from exc
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"float value must be finite{where}")
        return repr(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"unsupported cell value type {type(value).__name__}{where}")


def _sort_key(value: Any) -> tuple[int, Any]:
    if value is None:
        return (0, 0)
    if isinstance(value, bool):
        return (1, int(value))
    if isinstance(value, (int, float)):
        return (2, value)
    return (3, value)


# ------------------------------------------------------------------ escaping


def _escape_char(ch: str, fmt: str) -> str:
    if fmt == "markdown":
        if ch == "\\":
            return "\\\\"
        if ch == "|":
            return "\\|"
        if ord(ch) < 32 or ord(ch) == 127:
            return " "
        return ch
    # ascii
    if ch == "\\":
        return "\\\\"
    if ch in _CONTROL_ESCAPES:
        return _CONTROL_ESCAPES[ch]
    code = ord(ch)
    if code < 32 or code == 127:
        return f"\\x{code:02x}"
    if code > 126:
        if code <= 0xFFFF:
            return f"\\u{code:04x}"
        return f"\\U{code:08x}"
    return ch


def _render_text(text: str, fmt: str, max_width: int | None) -> str:
    tokens = [_escape_char(ch, fmt) for ch in text]
    full = "".join(tokens)
    if max_width is None or len(full) <= max_width:
        return full
    if max_width <= len(_ELLIPSIS):
        budget, suffix = max_width, ""
    else:
        budget, suffix = max_width - len(_ELLIPSIS), _ELLIPSIS
    out: list[str] = []
    used = 0
    for token in tokens:
        if used + len(token) > budget:
            break
        out.append(token)
        used += len(token)
    return "".join(out) + suffix


# ------------------------------------------------------------------ layout


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown(
    head: list[str], cells: list[list[str]], cols: list[Column], widths: list[int]
) -> str:
    def line(parts: list[str]) -> str:
        return "| " + " | ".join(parts) + " |"

    rule = []
    for col, width in zip(cols, widths):
        if col.align == "right":
            rule.append("-" * (width - 1) + ":")
        elif col.align == "center":
            rule.append(":" + "-" * (width - 2) + ":")
        else:
            rule.append("-" * width)
    out = [
        line([_pad(h, w, "left") for h, w in zip(head, widths)]),
        line(rule),
    ]
    for row in cells:
        out.append(line([_pad(t, w, c.align) for t, w, c in zip(row, widths, cols)]))
    return "\n".join(out)


def _ascii(
    head: list[str], cells: list[list[str]], cols: list[Column], widths: list[int]
) -> str:
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(parts: list[str]) -> str:
        return "|" + "|".join(f" {p} " for p in parts) + "|"

    out = [rule, line([_pad(h, w, "left") for h, w in zip(head, widths)]), rule]
    for row in cells:
        out.append(line([_pad(t, w, c.align) for t, w, c in zip(row, widths, cols)]))
    out.append(rule)
    return "\n".join(out)
