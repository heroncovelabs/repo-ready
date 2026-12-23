"""Canonicalize URL query strings.

``canonicalize_query`` rewrites a raw query string (the part after ``?``,
without the ``?``) into a canonical form:

- empty parameters produced by stray separators (``a=1&&b=2``) are dropped;
- each key and value is normalized per RFC 3986 section 6.2.2: percent-escapes
  of unreserved characters (``A-Z a-z 0-9 - . _ ~``) are decoded, remaining
  escapes use upper-case hex digits, and characters that are not allowed
  literally in a query (spaces, non-ASCII text, ...) are percent-encoded as
  UTF-8;
- parameters are sorted by key, then by value; repeated keys are kept.  A bare
  key (``a``) is distinct from a key with an empty value (``a=``) and sorts
  before it.

``+`` is kept literally because its meaning (space or plus) depends on the
consumer.  ``canonicalize_url`` applies the same normalization to the query of
a full URL and strips an empty fragment (a trailing ``#``) and an empty query
(a trailing ``?``); a non-empty fragment is preserved unchanged.

Malformed percent-escapes, lone surrogates, ASCII control characters in a URL
and non-string inputs are rejected explicitly.  Only the Python standard
library is used and the output depends on nothing but the input.
"""

from __future__ import annotations

import string
from urllib.parse import urlsplit, urlunsplit

__all__ = ["canonicalize_query", "canonicalize_url"]

_HEX_DIGITS = frozenset(string.hexdigits)
_UNRESERVED = frozenset(string.ascii_letters + string.digits + "-._~")
# Characters allowed literally inside a query parameter.  ``&`` never reaches
# a component because it separates parameters, and ``#`` cannot appear in a
# query, so both are encoded if they somehow do.
_LITERAL_SAFE = _UNRESERVED | frozenset("!$'()*+,;=:@/?")

_Param = tuple[str, str | None]


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _encode_char(char: str) -> str:
    try:
        data = char.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"cannot encode character {char!r} as UTF-8") from exc
    return "".join(f"%{byte:02X}" for byte in data)


def _normalize_component(text: str) -> str:
    """Return ``text`` with RFC 3986 percent-encoding normalization applied."""
    parts: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "%":
            hex_pair = text[index + 1 : index + 3]
            if len(hex_pair) != 2 or not set(hex_pair) <= _HEX_DIGITS:
                raise ValueError(
                    f"malformed percent-escape at index {index} in {text!r}"
                )
            decoded = chr(int(hex_pair, 16))
            parts.append(decoded if decoded in _UNRESERVED else f"%{hex_pair.upper()}")
            index += 3
            continue
        parts.append(char if char in _LITERAL_SAFE else _encode_char(char))
        index += 1
    return "".join(parts)


def _parse_param(segment: str) -> _Param:
    key, sep, value = segment.partition("=")
    return _normalize_component(key), (_normalize_component(value) if sep else None)


def _param_sort_key(param: _Param) -> tuple[str, bool, str]:
    key, value = param
    return key, value is not None, value or ""


def _format_param(param: _Param) -> str:
    key, value = param
    return key if value is None else f"{key}={value}"


def canonicalize_query(query: str) -> str:
    """Return the canonical form of a raw query string (without leading ``?``).

    Raises ``TypeError`` for non-string input and ``ValueError`` for malformed
    percent-escapes or characters that cannot be encoded as UTF-8.
    """
    _require_str(query, "query")
    params = [_parse_param(segment) for segment in query.split("&") if segment]
    return "&".join(_format_param(param) for param in sorted(params, key=_param_sort_key))


def canonicalize_url(url: str) -> str:
    """Return ``url`` with a canonical query and without an empty fragment.

    The scheme is lower-cased (as ``urllib.parse.urlsplit`` does); authority,
    path and non-empty fragments are left untouched.
    Raises ``TypeError`` for non-string input and ``ValueError`` for ASCII
    control characters (which URL parsing would silently drop), malformed
    percent-escapes in the query, or an unparseable URL.
    """
    _require_str(url, "url")
    for index, char in enumerate(url):
        if ord(char) < 0x20 or ord(char) == 0x7F:
            raise ValueError(f"control character {char!r} at index {index} in URL")
    parts = urlsplit(url)
    return urlunsplit(parts._replace(query=canonicalize_query(parts.query)))
