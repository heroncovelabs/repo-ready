"""Canonicalize URL query strings: sort params, normalize percent-encoding, drop empty fragments."""

from __future__ import annotations

import re
from urllib.parse import quote_from_bytes, unquote_to_bytes

__all__ = ["CanonicalizeError", "canonicalize_query", "canonicalize_url"]

_BAD_PERCENT = re.compile(r"%(?![0-9A-Fa-f]{2})")
_CONTROL = re.compile(r"[\x00-\x20\x7f]")


class CanonicalizeError(ValueError):
    """Raised for invalid input."""


def _check(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise CanonicalizeError(f"{name} must be a str")
    if _CONTROL.search(value):
        raise CanonicalizeError(f"{name} contains whitespace or control characters")
    if _BAD_PERCENT.search(value):
        raise CanonicalizeError(f"{name} contains malformed percent-encoding")
    return value


def _norm(component: str) -> str:
    raw = unquote_to_bytes(component.replace("+", " "))
    return quote_from_bytes(raw, safe="")


def canonicalize_query(query: str) -> str:
    """Return the canonical form of a query string (no leading '?').

    Empty items are dropped, components are re-encoded with uppercase hex and
    only unreserved characters left bare ('+' becomes %20), and pairs are
    sorted by (key, value).
    """
    text = _check(query, "query")
    if text.startswith("?"):
        text = text[1:]
    pairs: list[tuple[str, str | None]] = []
    for item in text.split("&"):
        if item == "":
            continue
        key, sep, value = item.partition("=")
        pairs.append((_norm(key), _norm(value) if sep else None))
    pairs.sort(key=lambda p: (p[0], p[1] is not None, p[1] or ""))
    return "&".join(k if v is None else f"{k}={v}" for k, v in pairs)


def canonicalize_url(url: str) -> str:
    """Canonicalize the query of a URL and strip an empty fragment.

    A fragment that is just '#' is removed; a non-empty fragment is kept as is.
    An empty query ('?' alone, or only empty items) is removed.
    """
    text = _check(url, "url")
    if not text:
        raise CanonicalizeError("url must not be empty")
    base, hash_sep, fragment = text.partition("#")
    head, q_sep, query = base.partition("?")
    out = head
    if q_sep:
        canon = canonicalize_query(query)
        if canon:
            out += "?" + canon
    if hash_sep and fragment:
        out += "#" + fragment
    return out
