"""Parse RFC 7230 ``key=value`` parameter lists with quoted strings.

The grammar follows RFC 7230 section 3.2.6 and the header parameter rule
used by ``Content-Type`` and similar headers::

    parameters  = *( OWS ";" OWS [ parameter ] )
    parameter   = token "=" ( token / quoted-string )
    quoted-string = DQUOTE *( qdtext / quoted-pair ) DQUOTE
    quoted-pair = "\\" ( HTAB / SP / VCHAR / obs-text )

Empty segments between semicolons are allowed and skipped.  No whitespace is
permitted around ``=``.  Duplicate names are kept, in order, so the caller
decides how to resolve them.

Malformed input raises :class:`ParameterError`; an unclosed quoted string is
reported as such.  Error messages state only the offset of the problem and
never echo parameter values.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

_TOKEN_CHARS = frozenset(string.ascii_letters + string.digits + "!#$%&'*+-.^_`|~")
_HTAB = 0x09
_SP = 0x20
_DQUOTE = '"'
_BACKSLASH = "\\"
_SEMICOLON = ";"
_EQUALS = "="
_OWS = frozenset({" ", "\t"})


class ParameterError(ValueError):
    """Raised when a parameter list is malformed."""


@dataclass(frozen=True)
class KeyValue:
    """One parsed parameter: its name and its unquoted value."""

    name: str
    value: str


def _is_qdtext(char: str) -> bool:
    """Return True if ``char`` is ``qdtext`` (RFC 7230 section 3.2.6)."""
    code = ord(char)
    return (
        code == _HTAB
        or code == _SP
        or code == 0x21
        or 0x23 <= code <= 0x5B
        or 0x5D <= code <= 0x7E
        or 0x80 <= code <= 0xFF
    )


def _is_quoted_pair_char(char: str) -> bool:
    """Return True if ``char`` may follow a backslash in a quoted-pair."""
    code = ord(char)
    return code == _HTAB or code == _SP or 0x21 <= code <= 0x7E or 0x80 <= code <= 0xFF


def _skip_ows(text: str, index: int) -> int:
    """Return the index of the first non-whitespace character from ``index``."""
    while index < len(text) and text[index] in _OWS:
        index += 1
    return index


def _read_token(text: str, index: int) -> int:
    """Return the index just past the run of token characters at ``index``."""
    while index < len(text) and text[index] in _TOKEN_CHARS:
        index += 1
    return index


def _read_quoted_string(text: str, start: int) -> tuple[str, int]:
    """Decode the quoted-string opening at ``start``.

    Returns the unescaped value and the index just past the closing quote.
    """
    index = start + 1
    pieces: list[str] = []
    while index < len(text):
        char = text[index]
        if char == _DQUOTE:
            return "".join(pieces), index + 1
        if char == _BACKSLASH:
            if index + 1 >= len(text):
                break  # a dangling escape means the string is unclosed
            escaped = text[index + 1]
            if not _is_quoted_pair_char(escaped):
                raise ParameterError(
                    f"invalid escaped character at offset {index + 1}"
                )
            pieces.append(escaped)
            index += 2
            continue
        if not _is_qdtext(char):
            raise ParameterError(f"invalid character in quoted string at offset {index}")
        pieces.append(char)
        index += 1
    raise ParameterError(f"unclosed quoted string starting at offset {start}")


def parse_kv_params(text: str) -> tuple[KeyValue, ...]:
    """Parse an RFC 7230 parameter list such as ``a=1; b="x y"``.

    Whitespace (SP/HTAB) around the semicolons is ignored, empty segments are
    skipped, and quoted values are unescaped (``\\"`` becomes ``"``).  An empty
    or whitespace-only input yields an empty tuple.

    Raises:
        TypeError: if ``text`` is not a string.
        ParameterError: on a missing or empty name or value, a missing ``=``,
            an unclosed quoted string, an invalid character, or trailing
            content after a value.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    params: list[KeyValue] = []
    index = 0
    while True:
        index = _skip_ows(text, index)
        if index >= len(text):
            break
        if text[index] == _SEMICOLON:
            index += 1  # empty parameter
            continue

        name_end = _read_token(text, index)
        if name_end == index:
            raise ParameterError(f"invalid parameter name at offset {index}")
        name = text[index:name_end]

        if name_end >= len(text) or text[name_end] != _EQUALS:
            raise ParameterError(f"missing '=' after parameter name at offset {name_end}")
        index = name_end + 1

        if index < len(text) and text[index] == _DQUOTE:
            value, index = _read_quoted_string(text, index)
        else:
            value_end = _read_token(text, index)
            if value_end == index:
                raise ParameterError(f"missing value at offset {index}")
            value = text[index:value_end]
            index = value_end

        index = _skip_ows(text, index)
        if index < len(text) and text[index] != _SEMICOLON:
            raise ParameterError(f"unexpected character at offset {index}")
        params.append(KeyValue(name=name, value=value))
    return tuple(params)
