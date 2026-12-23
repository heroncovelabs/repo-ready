"""Parse RFC 7230 ``key=value`` parameter lists with quoted strings."""

from __future__ import annotations

_TOKEN_CHARS = frozenset(
    "!#$%&'*+-.^_`|~0123456789"
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
)
_OWS = " \t"


class KVParseError(ValueError):
    """Raised when a parameter list is malformed."""


def _skip_ows(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in _OWS:
        pos += 1
    return pos


def _read_token(text: str, pos: int, what: str) -> tuple[str, int]:
    start = pos
    while pos < len(text) and text[pos] in _TOKEN_CHARS:
        pos += 1
    if pos == start:
        raise KVParseError(f"expected {what} at position {start}")
    return text[start:pos], pos


def _read_quoted(text: str, pos: int) -> tuple[str, int]:
    """Read a quoted-string starting at the opening quote."""
    start = pos
    pos += 1
    out: list[str] = []
    while pos < len(text):
        ch = text[pos]
        if ch == "\\":
            if pos + 1 >= len(text):
                raise KVParseError(f"dangling escape at position {pos}")
            nxt = text[pos + 1]
            if nxt in "\r\n" or (ord(nxt) < 0x20 and nxt != "\t") or ord(nxt) == 0x7F:
                raise KVParseError(f"invalid escaped character at position {pos + 1}")
            out.append(nxt)
            pos += 2
        elif ch == '"':
            return "".join(out), pos + 1
        elif (ord(ch) < 0x20 and ch != "\t") or ord(ch) == 0x7F:
            raise KVParseError(f"invalid control character at position {pos}")
        else:
            out.append(ch)
            pos += 1
    raise KVParseError(f"unclosed quoted string starting at position {start}")


def parse_params(text: str, *, allow_duplicates: bool = False) -> dict[str, str]:
    """Parse ``a=b; c="d \\" e"`` into an ordered dict.

    Parameters are separated by ``;``. Names are case-insensitive tokens and
    are lowercased. Values are tokens or quoted strings (backslash escapes
    are resolved). Empty input yields ``{}``. Anything unrecognised (empty
    items, missing ``=``, bad tokens, unclosed quotes, trailing text after a
    quoted string, duplicate names unless allowed) raises ``KVParseError``.
    With ``allow_duplicates`` the last value wins.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    result: dict[str, str] = {}
    pos = _skip_ows(text, 0)
    if pos == len(text):
        return result
    while True:
        name, pos = _read_token(text, pos, "parameter name")
        name = name.lower()
        if pos >= len(text) or text[pos] != "=":
            raise KVParseError(f"expected '=' after {name!r} at position {pos}")
        pos += 1
        if pos < len(text) and text[pos] == '"':
            value, pos = _read_quoted(text, pos)
        else:
            value, pos = _read_token(text, pos, "parameter value")
        if name in result and not allow_duplicates:
            raise KVParseError(f"duplicate parameter {name!r}")
        result[name] = value
        pos = _skip_ows(text, pos)
        if pos == len(text):
            return result
        if text[pos] != ";":
            raise KVParseError(f"unexpected character {text[pos]!r} at position {pos}")
        pos = _skip_ows(text, pos + 1)
        if pos == len(text):
            raise KVParseError("empty parameter after ';'")
