"""Parse HTTP entity tags and evaluate If-None-Match (RFC 9110)."""

from __future__ import annotations

from dataclasses import dataclass


class ETagError(ValueError):
    """Raised for malformed entity tags or If-None-Match values."""


@dataclass(frozen=True)
class ETag:
    """A parsed entity tag; ``opaque`` excludes the surrounding quotes."""

    opaque: str
    weak: bool = False

    def __str__(self) -> str:
        return ("W/" if self.weak else "") + '"' + self.opaque + '"'


def _valid_opaque(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if not (code == 0x21 or 0x23 <= code <= 0x7E or 0x80 <= code <= 0xFF):
            return False
    return True


def _parse_at(text: str, pos: int) -> tuple[ETag, int]:
    weak = False
    if text.startswith("W/", pos):
        weak = True
        pos += 2
    if pos >= len(text) or text[pos] != '"':
        raise ETagError(f"invalid entity tag in {text!r}")
    end = text.find('"', pos + 1)
    if end == -1:
        raise ETagError(f"unterminated entity tag in {text!r}")
    opaque = text[pos + 1 : end]
    if not _valid_opaque(opaque):
        raise ETagError(f"invalid character in entity tag {text!r}")
    return ETag(opaque, weak), end + 1


def parse_etag(value: str) -> ETag:
    """Parse a single strong or weak entity tag (no surrounding spaces)."""
    if not isinstance(value, str):
        raise ETagError("entity tag must be a string")
    tag, pos = _parse_at(value, 0)
    if pos != len(value):
        raise ETagError(f"trailing data after entity tag {value!r}")
    return tag


def parse_if_none_match(header: str) -> list[ETag] | None:
    """Parse an If-None-Match value; returns None for ``*``, else the tags."""
    if not isinstance(header, str):
        raise ETagError("header must be a string")
    text = header.strip(" \t")
    if not text:
        raise ETagError("empty If-None-Match value")
    if text == "*":
        return None
    tags: list[ETag] = []
    pos = 0
    while True:
        while pos < len(text) and text[pos] in " \t":
            pos += 1
        tag, pos = _parse_at(text, pos)
        tags.append(tag)
        while pos < len(text) and text[pos] in " \t":
            pos += 1
        if pos == len(text):
            return tags
        if text[pos] != ",":
            raise ETagError(f"expected ',' in {header!r}")
        pos += 1


def strong_compare(a: ETag, b: ETag) -> bool:
    """Strong comparison: both strong and identical opaque tags."""
    return not a.weak and not b.weak and a.opaque == b.opaque


def weak_compare(a: ETag, b: ETag) -> bool:
    """Weak comparison: opaque tags identical, weakness ignored."""
    return a.opaque == b.opaque


def if_none_match_passes(header: str, current: str | None) -> bool:
    """Evaluate If-None-Match using weak comparison.

    Returns True when the condition is true (request proceeds) and False
    when it is false (GET/HEAD should answer 304, others 412).
    ``current`` is the current entity tag, or None if no representation exists.
    """
    tags = parse_if_none_match(header)
    if current is None:
        return True
    if tags is None:
        return False
    cur = parse_etag(current)
    return not any(weak_compare(t, cur) for t in tags)


def if_none_match_status(header: str, current: str | None, method: str) -> int | None:
    """Return 304/412 when the condition fails, or None to proceed."""
    if not isinstance(method, str) or not method:
        raise ETagError("method must be a non-empty string")
    if if_none_match_passes(header, current):
        return None
    return 304 if method.upper() in ("GET", "HEAD") else 412
