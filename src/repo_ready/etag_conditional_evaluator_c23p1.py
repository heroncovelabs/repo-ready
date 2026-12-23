"""Evaluate HTTP If-Match / If-None-Match preconditions (RFC 9110 section 13)."""

from __future__ import annotations

import re

__all__ = ["ETagError", "parse_etag", "parse_condition", "evaluate_preconditions"]

_ETAG_RE = re.compile(r'(W/)?"([\x21\x23-\x7e\x80-\xff]*)"')
_OWS_RE = re.compile(r"[ \t]*")
_SAFE_METHODS = frozenset({"GET", "HEAD"})


class ETagError(ValueError):
    """Raised for malformed ETags, headers or unsupported inputs."""


def parse_etag(value: str) -> tuple[bool, str]:
    """Parse one entity-tag into ``(is_weak, opaque_tag)``."""
    if not isinstance(value, str):
        raise ETagError("etag must be a string")
    m = _ETAG_RE.fullmatch(value)
    if m is None:
        raise ETagError(f"invalid entity-tag: {value!r}")
    return m.group(1) is not None, m.group(2)


def _skip_ows(text: str, pos: int) -> int:
    m = _OWS_RE.match(text, pos)
    return m.end() if m else pos


def parse_condition(header: str) -> list[tuple[bool, str]] | None:
    """Parse a header value. Returns None for ``*``, else a list of entity-tags."""
    if not isinstance(header, str):
        raise ETagError("header must be a string or None")
    text = header.strip(" \t")
    if not text:
        raise ETagError("empty precondition header")
    if text == "*":
        return None
    tags: list[tuple[bool, str]] = []
    pos = 0
    while True:
        m = _ETAG_RE.match(text, pos)
        if m is None:
            raise ETagError(f"invalid entity-tag list: {header!r}")
        tags.append((m.group(1) is not None, m.group(2)))
        pos = _skip_ows(text, m.end())
        if pos == len(text):
            return tags
        if text[pos] != ",":
            raise ETagError(f"invalid entity-tag list: {header!r}")
        pos = _skip_ows(text, pos + 1)
        if pos == len(text):
            raise ETagError(f"empty list item in: {header!r}")


def evaluate_preconditions(
    current_etag: str | None,
    if_match: str | None = None,
    if_none_match: str | None = None,
    method: str = "GET",
) -> int:
    """Return the status decision: 200 (proceed), 304 or 412.

    ``current_etag`` is None when the resource does not exist.
    If-Match uses strong comparison and is evaluated first; If-None-Match uses
    weak comparison and yields 304 for GET/HEAD, 412 for other methods.
    """
    if not isinstance(method, str) or not method.strip():
        raise ETagError("method must be a non-empty string")
    verb = method.strip().upper()
    current = parse_etag(current_etag) if current_etag is not None else None
    im = parse_condition(if_match) if if_match is not None else None
    inm = parse_condition(if_none_match) if if_none_match is not None else None

    if if_match is not None:
        if current is None:
            return 412
        if im is not None and (
            current[0] or not any(not weak and tag == current[1] for weak, tag in im)
        ):
            return 412
    if if_none_match is not None and current is not None:
        if inm is None or any(tag == current[1] for _, tag in inm):
            return 304 if verb in _SAFE_METHODS else 412
    return 200
