"""Canonicalize URL query strings.

Canonicalization sorts query parameters, normalizes percent-encoding per
RFC 3986 section 6.2.2, and strips empty fragments, so that equivalent URLs
compare equal as plain strings.

Percent-encoding normalization is semantics-preserving:

* escapes of unreserved characters (``A-Z a-z 0-9 - . _ ~``) are decoded;
* all other escapes are kept, with their hex digits upper-cased;
* characters that may not appear literally in a query (spaces, non-ASCII,
  control characters, ...) are UTF-8 percent-encoded;
* ``+`` is left untouched, because its meaning (literal plus or space)
  depends on the server.
"""

from __future__ import annotations

import string
from urllib.parse import urlsplit, urlunsplit

__all__ = ["canonicalize_query", "canonicalize_url", "normalize_percent_encoding"]

_HEX_DIGITS = frozenset(string.hexdigits)
_UNRESERVED = frozenset(string.ascii_letters + string.digits + "-._~")
# Characters allowed literally inside a query key or value (RFC 3986 "query"
# production), excluding the "&" and "=" delimiters handled by the parser.
_QUERY_SAFE = _UNRESERVED | frozenset("!$'()*+,;:@/?")

Param = tuple[str, str | None]


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def normalize_percent_encoding(component: str, *, extra_safe: str = "") -> str:
    """Return ``component`` with normalized percent-encoding.

    ``extra_safe`` lists additional characters that are kept literally.
    Raises ``ValueError`` for a ``%`` not followed by two hex digits.
    """
    _require_str(component, "component")
    safe = _QUERY_SAFE | frozenset(extra_safe)
    out: list[str] = []
    i = 0
    while i < len(component):
        char = component[i]
        if char == "%":
            digits = component[i + 1 : i + 3]
            if len(digits) != 2 or not set(digits) <= _HEX_DIGITS:
                raise ValueError(f"invalid percent-escape at index {i} in {component!r}")
            decoded = chr(int(digits, 16))
            out.append(decoded if decoded in _UNRESERVED else f"%{digits.upper()}")
            i += 3
            continue
        if char in safe:
            out.append(char)
        else:
            out.extend(f"%{byte:02X}" for byte in char.encode("utf-8", "surrogatepass"))
        i += 1
    return "".join(out)


def _parse_params(query: str) -> list[Param]:
    params: list[Param] = []
    for segment in query.split("&"):
        if not segment:
            continue
        key, sep, value = segment.partition("=")
        if not key:
            raise ValueError(f"query parameter has an empty name: {segment!r}")
        params.append(
            (
                normalize_percent_encoding(key),
                normalize_percent_encoding(value, extra_safe="=") if sep else None,
            )
        )
    return params


def _sort_key(param: Param) -> tuple[str, bool, str]:
    key, value = param
    # Bare keys ("a") sort before keys with an empty value ("a=").
    return (key, value is not None, value or "")


def canonicalize_query(query: str) -> str:
    """Return the canonical form of a raw query string (without the ``?``).

    Parameters are sorted by name, then value; duplicates are preserved.
    Empty segments (``a=1&&b=2``) are dropped, and the distinction between a
    bare key (``a``) and an empty value (``a=``) is preserved.
    Raises ``TypeError`` for non-str input and ``ValueError`` for malformed
    percent-escapes or parameters with an empty name.
    """
    _require_str(query, "query")
    if "#" in query:
        raise ValueError("query must not contain a fragment delimiter '#'")
    params = sorted(_parse_params(query), key=_sort_key)
    return "&".join(key if value is None else f"{key}={value}" for key, value in params)


def canonicalize_url(url: str) -> str:
    """Return ``url`` with a canonical query and any empty fragment removed.

    The scheme is lower-cased; authority, path, and non-empty fragments are
    kept unchanged.
    Raises ``TypeError`` for non-str input and ``ValueError`` for an empty
    URL or an invalid query.
    """
    _require_str(url, "url")
    if not url.strip():
        raise ValueError("url must not be empty")
    parts = urlsplit(url)
    # urlunsplit omits an empty query ("?") and an empty fragment ("#").
    return urlunsplit(parts._replace(query=canonicalize_query(parts.query)))
