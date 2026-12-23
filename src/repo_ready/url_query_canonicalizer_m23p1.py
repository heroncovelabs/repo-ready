"""Canonicalize the query string of a URL following RFC 3986.

Rules
-----
Parameters
    The query is split on ``&`` and each parameter on its first ``=``.
    Parameters are sorted by normalized name, then by normalized value, in
    code point order.  Repeated parameters are all kept.  ``a`` (no value)
    and ``a=`` (empty value) stay distinct, with ``a`` sorting first.  Empty
    parameters (``a=1&&b=2``) are dropped, as is the ``?`` of a query with no
    parameters left.
Percent-encoding
    Escapes of unreserved characters (``A-Z a-z 0-9 - . _ ~``) are decoded and
    all other escapes use uppercase hex digits.  Characters that may not
    appear literally in a query, including spaces and non-ASCII text, are
    encoded as UTF-8 escapes.  A ``%`` that does not start a valid escape
    becomes ``%25``.  Reserved characters are never decoded or newly encoded,
    so ``%26`` does not become a separator and ``+`` stays distinct from
    ``%20``.
Fragments
    An empty fragment (a trailing ``#``) is removed.  A non-empty fragment is
    kept exactly as written.

Everything before the query (scheme, authority and path) is kept exactly as
written.  Canonicalization is idempotent.

Only the Python standard library is used; results are fully deterministic.
"""

import re

__all__ = ["canonicalize_query", "canonicalize_url"]

_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
# Characters allowed literally in a query (RFC 3986 section 3.4).
_QUERY_LITERALS = _UNRESERVED | frozenset("!$&'()*+,;=:@/?")

# A valid percent escape, or else any single character.
_TOKEN = re.compile(r"%([0-9A-Fa-f]{2})|(.)", re.DOTALL)


def _normalize_token(match: re.Match[str]) -> str:
    hex_digits, char = match.groups()
    if hex_digits is not None:
        decoded = chr(int(hex_digits, 16))
        return decoded if decoded in _UNRESERVED else f"%{hex_digits.upper()}"
    if char in _QUERY_LITERALS:
        return char
    return "".join(f"%{byte:02X}" for byte in char.encode("utf-8"))


def _normalize(component: str) -> str:
    """Normalize the percent-encoding of one parameter name or value."""
    return _TOKEN.sub(_normalize_token, component)


def canonicalize_query(query: str) -> str:
    """Return the canonical form of ``query``, given without its leading ``?``.

    A ``#`` in ``query`` is treated as data and encoded as ``%23``.

    Raises:
        TypeError: ``query`` is not a ``str``.
        UnicodeEncodeError: ``query`` contains a lone surrogate.
    """
    if not isinstance(query, str):
        raise TypeError(f"query must be a str, got {type(query).__name__}")

    parameters = []
    for parameter in query.split("&"):
        if not parameter:
            continue
        name, separator, value = parameter.partition("=")
        parameters.append((_normalize(name), separator, _normalize(value)))

    # The separator is "" or "=", so valueless parameters sort first.
    parameters.sort()
    return "&".join("".join(parts) for parts in parameters)


def canonicalize_url(url: str) -> str:
    """Return ``url`` with a canonical query and no empty fragment.

    Absolute URLs and relative references are both accepted.

    Raises:
        TypeError: ``url`` is not a ``str``.
        UnicodeEncodeError: the query contains a lone surrogate.
    """
    if not isinstance(url, str):
        raise TypeError(f"url must be a str, got {type(url).__name__}")

    # Split by hand: urllib.parse would also rewrite other parts of the URL.
    remainder, _, fragment = url.partition("#")
    base, _, query = remainder.partition("?")

    query = canonicalize_query(query)
    if query:
        base = f"{base}?{query}"
    if fragment:
        base = f"{base}#{fragment}"
    return base
