"""Canonicalize URL query strings for stable comparison and caching keys.

``canonicalize_query`` rewrites a raw query string (without the leading ``?``)
into a canonical form:

* empty ``&``-separated segments are dropped;
* every key and value has its percent-encoding normalized: escapes of
  unreserved characters (RFC 3986 ``ALPHA / DIGIT / - . _ ~``) are decoded,
  all other escapes use uppercase hex digits, and characters that may not
  appear literally (spaces, non-ASCII text, ...) are UTF-8 percent-encoded;
* parameters are sorted by key, then by value, so duplicates keep their
  relative values but in a deterministic order.  ``a`` (no ``=``) and ``a=``
  are kept distinct.

``canonicalize_url`` applies the same treatment to the query of a full URL
and strips an empty fragment (a trailing ``#``).  Non-empty fragments, the
authority and path are left untouched; the scheme is lowercased by
``urllib.parse.urlsplit``.

Malformed percent-escapes and ASCII control characters raise ``ValueError``;
non-string input raises ``TypeError``.  Only the standard library is used.
"""

from __future__ import annotations

import string
from urllib.parse import urlsplit, urlunsplit

__all__ = [
    "canonicalize_query",
    "canonicalize_url",
    "normalize_percent_encoding",
]

UNRESERVED = frozenset(string.ascii_letters + string.digits + "-._~")
# Characters other than unreserved ones that may appear literally in a query
# key.  ``&``, ``=`` and ``#`` are excluded because they delimit the query.
KEY_SAFE = UNRESERVED | frozenset("!$'()*+,;:@/?")
# Values may additionally contain a literal ``=`` (only the first one splits).
VALUE_SAFE = KEY_SAFE | frozenset("=")
HEX_DIGITS = frozenset(string.hexdigits)


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    for char in value:
        if ord(char) < 0x20 or ord(char) == 0x7F:
            raise ValueError(f"{name} contains control character {char!r}")
    return value


def _escape(byte: int) -> str:
    return f"%{byte:02X}"


def normalize_percent_encoding(component: str, safe: frozenset[str] = KEY_SAFE) -> str:
    """Return ``component`` with canonical percent-encoding.

    Escapes of unreserved characters are decoded, remaining escapes are
    uppercased, and characters outside ``safe`` are UTF-8 percent-encoded.
    Raises ``ValueError`` for a ``%`` not followed by two hex digits.
    """
    _require_str(component, "component")
    parts: list[str] = []
    index = 0
    while index < len(component):
        char = component[index]
        if char == "%":
            digits = component[index + 1 : index + 3]
            if len(digits) != 2 or not all(d in HEX_DIGITS for d in digits):
                raise ValueError(f"malformed percent-escape at offset {index} in {component!r}")
            byte = int(digits, 16)
            decoded = chr(byte)
            parts.append(decoded if decoded in UNRESERVED else _escape(byte))
            index += 3
            continue
        if char in safe:
            parts.append(char)
        else:
            parts.extend(_escape(byte) for byte in char.encode("utf-8"))
        index += 1
    return "".join(parts)


def canonicalize_query(query: str) -> str:
    """Return the canonical form of a raw query string (without ``?``)."""
    _require_str(query, "query")
    params: list[tuple[str, str, str]] = []
    for segment in query.split("&"):
        if not segment:
            continue
        key, sep, value = segment.partition("=")
        params.append(
            (
                normalize_percent_encoding(key, KEY_SAFE),
                sep,
                normalize_percent_encoding(value, VALUE_SAFE),
            )
        )
    params.sort(key=lambda param: (param[0], param[2], param[1]))
    return "&".join(key + sep + value for key, sep, value in params)


def canonicalize_url(url: str) -> str:
    """Return ``url`` with a canonical query and any empty fragment removed."""
    _require_str(url, "url")
    parts = urlsplit(url)
    # urlunsplit omits an empty query or fragment, which drops a bare "?"/"#".
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, canonicalize_query(parts.query), parts.fragment)
    )
