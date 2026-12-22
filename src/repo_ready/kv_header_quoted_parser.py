"""Parse RFC 7230 ``key=value`` parameter lists from header field values.

The grammar follows RFC 7230 section 3.2.6 (``token``, ``quoted-string`` and
``quoted-pair``) and the ``transfer-parameter`` rule of section 4::

    parameter = token BWS "=" BWS ( token / quoted-string )

Parameters are separated by ``;`` (the default) or ``,``, with optional spaces
or tabs around the delimiter.  As recommended for lists in section 7, empty
elements (``a=1;;b=2``, a leading or a trailing delimiter) are ignored.

Inside a quoted string a backslash escapes the next character, which is kept
literally: ``\\n`` means the letter ``n``, not a newline.  Delimiters and
``=`` have no special meaning there.

The input is treated as ISO-8859-1 decoded header text: U+0080 to U+00FF
(``obs-text``) is allowed in quoted strings only, while higher code points and
control characters other than horizontal tab are rejected everywhere.

Malformed input is never repaired; it raises :class:`KvHeaderError`.
Only the Python standard library is used; results are fully deterministic.
"""

import string

__all__ = ["KvHeaderError", "parse_kv_header"]

_TOKEN_CHARS = frozenset("!#$%&'*+-.^_`|~" + string.ascii_letters + string.digits)
_WHITESPACE = " \t"
_DELIMITERS = (";", ",")


class KvHeaderError(ValueError):
    """A malformed parameter list.

    ``position`` is the 0-based character offset of the problem.  For an
    unclosed quoted string it is the offset of the opening quote.
    """

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


def _skip_whitespace(text: str, index: int) -> int:
    while index < len(text) and text[index] in _WHITESPACE:
        index += 1
    return index


def _read_token(text: str, index: int, what: str) -> tuple[str, int]:
    end = index
    while end < len(text) and text[end] in _TOKEN_CHARS:
        end += 1
    if end == index:
        raise KvHeaderError(f"expected {what}", index)
    return text[index:end], end


def _is_quotable(char: str) -> bool:
    """Whether ``char`` is HTAB, SP, VCHAR or obs-text."""
    return char == "\t" or " " <= char <= "~" or "\x80" <= char <= "\xff"


def _read_quoted_string(text: str, start: int) -> tuple[str, int]:
    """Decode the quoted string opening at ``start``; return it and its end."""
    chars: list[str] = []
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == '"':
            return "".join(chars), index + 1
        if char == "\\":
            index += 1
            if index == len(text):
                break
            char = text[index]
        if not _is_quotable(char):
            raise KvHeaderError("invalid character in quoted string", index)
        chars.append(char)
        index += 1
    raise KvHeaderError("unclosed quoted string", start)


def parse_kv_header(value: str, *, delimiter: str = ";") -> list[tuple[str, str]]:
    """Parse a parameter list into ``(name, value)`` pairs.

    Args:
        value: The parameter list, without any leading field value such as a
            media type or transfer coding name.
        delimiter: Parameter separator, ``";"`` or ``","``.

    Returns:
        Pairs in input order.  Names are case-insensitive and are returned in
        lower case; values keep their case, with quotes and escapes removed.
        Repeated names are all returned, so the caller decides how to treat
        them.  An empty or blank input gives an empty list.

    Raises:
        TypeError: If ``value`` is not a ``str``.
        ValueError: If ``delimiter`` is not supported.
        KvHeaderError: If ``value`` is malformed, including an unclosed quoted
            string.  This is a subclass of ``ValueError``.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be a str, got {type(value).__name__}")
    if delimiter not in _DELIMITERS:
        raise ValueError(f"delimiter must be ';' or ',', got {delimiter!r}")

    pairs: list[tuple[str, str]] = []
    index = _skip_whitespace(value, 0)
    while index < len(value):
        if value[index] == delimiter:
            index = _skip_whitespace(value, index + 1)
            continue

        name, index = _read_token(value, index, "parameter name")
        index = _skip_whitespace(value, index)
        if not value.startswith("=", index):
            raise KvHeaderError("expected '='", index)
        index = _skip_whitespace(value, index + 1)
        if value.startswith('"', index):
            item, index = _read_quoted_string(value, index)
        else:
            item, index = _read_token(value, index, "parameter value")
        pairs.append((name.lower(), item))

        index = _skip_whitespace(value, index)
        if index < len(value) and value[index] != delimiter:
            raise KvHeaderError(f"expected {delimiter!r}", index)
    return pairs
