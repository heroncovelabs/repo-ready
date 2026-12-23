"""Parse RFC 7230 ``key=value`` parameter lists with quoted-string values.

The accepted grammar, taken from RFC 7230 section 3.2.6 and the parameter
rule used by media types and ``Content-Type``-style headers, is::

    params    = *OWS parameter *( OWS ";" OWS parameter ) *OWS / *OWS
    parameter = token "=" ( token / quoted-string )
    quoted-string = DQUOTE *( qdtext / quoted-pair ) DQUOTE
    quoted-pair   = "\\" ( HTAB / SP / VCHAR / obs-text )

``OWS`` (spaces and tabs) is allowed around ``;`` and at either end of the
list, but not around ``=``.  An empty or whitespace-only list yields an empty
tuple.  Inside a quoted string, a backslash escapes the following character,
so ``\\"`` yields a literal double quote and ``\\\\`` a literal backslash.

Malformed input raises :class:`ValueError` with the character offset of the
problem; the message never echoes parameter values.
"""

from __future__ import annotations

_TOKEN_SPECIAL = frozenset("!#$%&'*+-.^_`|~")
_DQUOTE = '"'
_BACKSLASH = "\\"
_SEMICOLON = ";"
_EQUALS = "="
_OWS = frozenset(" \t")


def _is_tchar(char: str) -> bool:
    """Return True if ``char`` is a RFC 7230 ``tchar``."""
    return char in _TOKEN_SPECIAL or (char.isascii() and char.isalnum())


def _is_quoted_char(char: str) -> bool:
    """Return True if ``char`` is HTAB, SP, VCHAR or obs-text (valid in quoted-pair)."""
    code = ord(char)
    return char == "\t" or 0x20 <= code <= 0x7E or 0x80 <= code <= 0xFF


def _is_qdtext(char: str) -> bool:
    """Return True if ``char`` may appear unescaped inside a quoted-string."""
    return _is_quoted_char(char) and char not in (_DQUOTE, _BACKSLASH)


def _skip_ows(text: str, pos: int) -> int:
    """Return the index of the first non-OWS character at or after ``pos``."""
    while pos < len(text) and text[pos] in _OWS:
        pos += 1
    return pos


def _read_token(text: str, pos: int) -> int:
    """Return the index just past the run of tchars starting at ``pos``."""
    while pos < len(text) and _is_tchar(text[pos]):
        pos += 1
    return pos


def _read_quoted_string(text: str, pos: int) -> tuple[str, int]:
    """Decode the quoted-string starting at ``pos`` (which holds DQUOTE).

    Returns the unescaped value and the index just past the closing DQUOTE.

    Raises:
        ValueError: if the string is unclosed or contains an invalid character.
    """
    start = pos
    pos += 1
    chars: list[str] = []
    while True:
        if pos >= len(text):
            raise ValueError(
                f"unclosed quoted string starting at offset {start}"
            )
        char = text[pos]
        if char == _DQUOTE:
            return "".join(chars), pos + 1
        if char == _BACKSLASH:
            pos += 1
            if pos >= len(text):
                raise ValueError(
                    f"unclosed quoted string starting at offset {start}"
                )
            if not _is_quoted_char(text[pos]):
                raise ValueError(
                    f"invalid character in quoted-pair at offset {pos}"
                )
            chars.append(text[pos])
        elif _is_qdtext(char):
            chars.append(char)
        else:
            raise ValueError(f"invalid character in quoted string at offset {pos}")
        pos += 1


def parse_kv_params(text: str) -> tuple[tuple[str, str], ...]:
    """Parse a ``;``-separated list of ``name=value`` parameters.

    Each value is either a token or a quoted-string; quoted-strings may hold
    ``;``, ``=`` and whitespace, and backslash escapes are decoded.  Names
    and values keep their case, and duplicate names are kept in order.

    Returns:
        A tuple of ``(name, value)`` pairs in input order.  Empty or
        whitespace-only input returns ``()``.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: for an unclosed quoted string, an invalid character, a
            missing name, ``=`` or value, a missing ``;`` separator, or an
            empty element such as a trailing or doubled ``;``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    pos = _skip_ows(text, 0)
    if pos == len(text):
        return ()

    params: list[tuple[str, str]] = []
    while True:
        name_end = _read_token(text, pos)
        if name_end == pos:
            raise ValueError(f"expected parameter name at offset {pos}")
        name = text[pos:name_end]

        pos = name_end
        if pos >= len(text) or text[pos] != _EQUALS:
            raise ValueError(f"expected '=' after parameter name at offset {pos}")
        pos += 1

        if pos < len(text) and text[pos] == _DQUOTE:
            value, pos = _read_quoted_string(text, pos)
        else:
            value_end = _read_token(text, pos)
            if value_end == pos:
                raise ValueError(f"expected parameter value at offset {pos}")
            value = text[pos:value_end]
            pos = value_end
        params.append((name, value))

        pos = _skip_ows(text, pos)
        if pos == len(text):
            return tuple(params)
        if text[pos] != _SEMICOLON:
            raise ValueError(f"expected ';' between parameters at offset {pos}")
        pos = _skip_ows(text, pos + 1)
