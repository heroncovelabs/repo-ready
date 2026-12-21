"""Rewrite SQL ``?`` positional placeholders without touching quoted text.

:func:`rewrite_placeholders` converts each ``?`` placeholder in a SQL
statement to the style expected by the target driver:

- ``"format"``: ``%s``, as used by DB-API drivers with the ``format``
  paramstyle; every literal ``%`` in the statement, including inside string
  literals and comments, is doubled to ``%%`` because those drivers scan the
  whole statement for ``%`` sequences;
- ``"numeric"``: ``$1``, ``$2``, ... numbered from 1 in order of appearance.

A ``?`` is left untouched when it appears inside:

- a single-quoted string literal (``'...'``, with ``''`` as an escaped
  quote), including ``E'...'`` strings where a backslash escapes the next
  character;
- a double-quoted identifier (``"..."``, with ``""`` as an escaped quote);
- a backtick-quoted identifier, with a doubled backtick as an escaped
  backtick;
- a dollar-quoted string (``$$...$$`` or ``$tag$...$tag$``);
- a ``--`` line comment or a ``/* ... */`` block comment (block comments
  nest, as in standard SQL).

Invalid input is rejected: a non-string statement raises :class:`TypeError`,
an unknown style raises :class:`ValueError`, and an unterminated quote or
block comment, or a ``"numeric"`` rewrite of a statement that already holds
``$n`` placeholders, raises :class:`SqlPlaceholderError` with the offending
offset. Only the Python standard library is used and the rewrite is a pure
function of its input, so results are fully deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["STYLES", "PlaceholderRewrite", "SqlPlaceholderError", "rewrite_placeholders"]

FORMAT = "format"
NUMERIC = "numeric"

# Supported output placeholder styles.
STYLES = (FORMAT, NUMERIC)


class SqlPlaceholderError(ValueError):
    """The statement cannot be rewritten safely; ``offset`` is the 0-based position."""

    def __init__(self, message: str, offset: int) -> None:
        super().__init__(f"{message} at offset {offset}")
        self.offset = offset


@dataclass(frozen=True)
class PlaceholderRewrite:
    """The rewritten statement and how many ``?`` placeholders it replaced."""

    sql: str
    count: int


def _is_identifier_char(char: str) -> bool:
    return char.isalnum() or char in ("_", "$")


def _dollar_tag_end(sql: str, start: int) -> int | None:
    """Return the index just past a ``$tag$`` opener at ``start``, or ``None``."""
    index = start + 1
    if index < len(sql) and (sql[index].isalpha() or sql[index] == "_"):
        while index < len(sql) and (sql[index].isalnum() or sql[index] == "_"):
            index += 1
    if index < len(sql) and sql[index] == "$":
        return index + 1
    return None


def _skip_quoted(sql: str, start: int, quote: str, backslash_escapes: bool) -> int:
    """Return the index just past the quoted run opened at ``start``."""
    index = start + 1
    while index < len(sql):
        char = sql[index]
        if backslash_escapes and char == "\\":
            index += 2
        elif char == quote:
            if sql.startswith(quote, index + 1):
                index += 2
            else:
                return index + 1
        else:
            index += 1
    raise SqlPlaceholderError(f"unterminated {quote} quote", start)


def _skip_block_comment(sql: str, start: int) -> int:
    """Return the index just past the (possibly nested) block comment at ``start``."""
    depth = 0
    index = start
    while index < len(sql):
        if sql.startswith("/*", index):
            depth += 1
            index += 2
        elif sql.startswith("*/", index):
            depth -= 1
            index += 2
            if depth == 0:
                return index
        else:
            index += 1
    raise SqlPlaceholderError("unterminated block comment", start)


def _skip_line_comment(sql: str, start: int) -> int:
    end = sql.find("\n", start)
    return len(sql) if end == -1 else end


def rewrite_placeholders(sql: str, style: str = FORMAT) -> PlaceholderRewrite:
    """Replace every ``?`` placeholder outside quotes and comments in ``sql``.

    ``style`` is one of :data:`STYLES`. See the module docstring for the
    quoting rules and the errors raised for invalid input.
    """
    if not isinstance(sql, str):
        raise TypeError(f"sql must be a str, not {type(sql).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {style!r}")

    # Spans of the input copied verbatim, interleaved with rewritten placeholders.
    pieces: list[str] = []
    count = 0
    index = 0
    while index < len(sql):
        char = sql[index]
        previous = sql[index - 1] if index else ""
        if char == "?":
            count += 1
            pieces.append("%s" if style == FORMAT else f"${count}")
            index += 1
            continue
        if char == "'":
            # E'...' strings allow backslash escapes; "name'..." is not an E prefix.
            before_prefix = sql[index - 2] if index >= 2 else ""
            escape_string = previous in ("E", "e") and not _is_identifier_char(before_prefix)
            end = _skip_quoted(sql, index, "'", backslash_escapes=escape_string)
        elif char in "\"`":
            end = _skip_quoted(sql, index, char, backslash_escapes=False)
        elif sql.startswith("--", index):
            end = _skip_line_comment(sql, index)
        elif sql.startswith("/*", index):
            end = _skip_block_comment(sql, index)
        elif char == "$" and not _is_identifier_char(previous):
            if index + 1 < len(sql) and sql[index + 1].isdigit():
                if style == NUMERIC:
                    raise SqlPlaceholderError("statement already uses $n placeholders", index)
                end = index + 1
            else:
                tag_end = _dollar_tag_end(sql, index)
                if tag_end is None:
                    end = index + 1
                else:
                    close = sql.find(sql[index:tag_end], tag_end)
                    if close == -1:
                        raise SqlPlaceholderError("unterminated dollar quote", index)
                    end = close + tag_end - index
        else:
            end = index + 1
        verbatim = sql[index:end]
        pieces.append(verbatim.replace("%", "%%") if style == FORMAT else verbatim)
        index = end
    return PlaceholderRewrite(sql="".join(pieces), count=count)
