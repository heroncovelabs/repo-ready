"""Parse HTTP ETags (RFC 9110) and evaluate comparisons and If-None-Match.

Pure standard library. Invalid input raises ``ValueError`` (or ``TypeError``
for non-string input).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ETag",
    "parse_etag",
    "parse_if_none_match",
    "strong_compare",
    "weak_compare",
    "if_none_match_passes",
]


@dataclass(frozen=True)
class ETag:
    """A parsed entity tag; ``opaque`` excludes the surrounding quotes."""

    opaque: str
    weak: bool = False

    def __str__(self) -> str:
        return ("W/" if self.weak else "") + '"' + self.opaque + '"'


def _valid_char(ch: str) -> bool:
    code = ord(ch)
    return code == 0x21 or 0x23 <= code <= 0x7E or 0x80 <= code <= 0xFF


def parse_etag(value: str) -> ETag:
    """Parse a single ETag such as ``"abc"`` or ``W/"abc"`` (no surrounding space)."""
    if not isinstance(value, str):
        raise TypeError("etag must be a string")
    text = value
    weak = False
    if text.startswith("W/"):
        weak = True
        text = text[2:]
    if len(text) < 2 or text[0] != '"' or text[-1] != '"':
        raise ValueError(f"invalid etag: {value!r}")
    opaque = text[1:-1]
    if not all(_valid_char(ch) for ch in opaque):
        raise ValueError(f"invalid etag: {value!r}")
    return ETag(opaque=opaque, weak=weak)


def _coerce(tag: ETag | str) -> ETag:
    if isinstance(tag, ETag):
        return tag
    return parse_etag(tag)


def strong_compare(a: ETag | str, b: ETag | str) -> bool:
    """Strong comparison: neither weak and opaque tags identical."""
    ta, tb = _coerce(a), _coerce(b)
    return not ta.weak and not tb.weak and ta.opaque == tb.opaque


def weak_compare(a: ETag | str, b: ETag | str) -> bool:
    """Weak comparison: opaque tags identical, weakness ignored."""
    ta, tb = _coerce(a), _coerce(b)
    return ta.opaque == tb.opaque


def parse_if_none_match(header: str) -> list[ETag] | str:
    """Parse an If-None-Match value; returns ``"*"`` or a list of ETags."""
    if not isinstance(header, str):
        raise TypeError("header must be a string")
    text = header.strip(" \t")
    if not text:
        raise ValueError("empty If-None-Match header")
    if text == "*":
        return "*"
    tags: list[ETag] = []
    pos = 0
    n = len(text)
    while True:
        while pos < n and text[pos] in " \t":
            pos += 1
        start = pos
        if text.startswith("W/", pos):
            pos += 2
        if pos >= n or text[pos] != '"':
            raise ValueError(f"invalid If-None-Match header: {header!r}")
        end = text.find('"', pos + 1)
        if end < 0:
            raise ValueError(f"invalid If-None-Match header: {header!r}")
        tags.append(parse_etag(text[start : end + 1]))
        pos = end + 1
        while pos < n and text[pos] in " \t":
            pos += 1
        if pos >= n:
            return tags
        if text[pos] != ",":
            raise ValueError(f"invalid If-None-Match header: {header!r}")
        pos += 1


def if_none_match_passes(header: str, current: ETag | str | None) -> bool:
    """Return True if the request precondition passes (proceed with request).

    ``current`` is the representation's current ETag, or ``None`` if it does
    not exist. Uses weak comparison. ``*`` fails when a representation exists.
    """
    parsed = parse_if_none_match(header)
    if current is None:
        return True
    cur = _coerce(current)
    if parsed == "*":
        return False
    return not any(weak_compare(t, cur) for t in parsed)
