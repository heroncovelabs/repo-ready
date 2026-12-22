"""Parse strong and weak HTTP entity tags (ETags) and evaluate If-None-Match.

Implements the subset of RFC 9110 (section 8.8.3) needed to compare entity
tags:

* ``parse_etag`` parses a single entity-tag (``"abc"`` or ``W/"abc"``).
* ``parse_etag_list`` parses a comma separated list of entity-tags, as used in
  the ``If-None-Match`` header field.
* ``strong_compare`` / ``weak_compare`` implement the strong and weak
  comparison functions.
* ``evaluate_if_none_match`` evaluates an ``If-None-Match`` header value
  against a current entity-tag.

All functions are pure and deterministic; invalid input raises ``ValueError``
with an explicit message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "ETag",
    "parse_etag",
    "parse_etag_list",
    "strong_compare",
    "weak_compare",
    "evaluate_if_none_match",
]

_WILDCARD = "*"
_WEAK_PREFIX = "W/"


@dataclass(frozen=True)
class ETag:
    """A parsed HTTP entity-tag.

    ``opaque`` holds the opaque-tag value *without* the surrounding quotes.
    """

    opaque: str
    weak: bool = False

    def __str__(self) -> str:
        prefix = _WEAK_PREFIX if self.weak else ""
        return f"{prefix}\"{self.opaque}\""


def _validate_opaque(opaque: str) -> None:
    if not isinstance(opaque, str):
        raise ValueError("opaque tag must be a string")
    for char in opaque:
        code = ord(char)
        # etagc = %x21 / %x23-7E / obs-text
        if code == 0x21 or 0x23 <= code <= 0x7E or 0x80 <= code <= 0xFF:
            continue
        raise ValueError(f"invalid character in opaque tag: {char!r}")


def parse_etag(value: str) -> ETag:
    """Parse a single entity-tag.

    Accepts ``"opaque"`` (strong) and ``W/"opaque"`` (weak). Surrounding
    optional whitespace is ignored. Raises ``ValueError`` for anything else.
    """
    if not isinstance(value, str):
        raise ValueError("entity-tag must be a string")
    text = value.strip(" \t")
    if not text:
        raise ValueError("empty entity-tag")
    weak = False
    if text.startswith(_WEAK_PREFIX):
        weak = True
        text = text[len(_WEAK_PREFIX):]
    elif text[:1] in ("w", "W"):
        raise ValueError(f"invalid weak prefix in entity-tag: {value!r}")
    if len(text) < 2 or not text.startswith('"') or not text.endswith('"'):
        raise ValueError(f"entity-tag must be quoted: {value!r}")
    opaque = text[1:-1]
    if '"' in opaque:
        raise ValueError(f"unescaped quote in entity-tag: {value!r}")
    _validate_opaque(opaque)
    return ETag(opaque=opaque, weak=weak)


def parse_etag_list(value: str) -> Tuple[Optional[bool], List[ETag]]:
    """Parse an ``If-None-Match`` style list of entity-tags.

    Returns ``(wildcard, tags)`` where ``wildcard`` is ``True`` when the value
    is ``*`` (in which case ``tags`` is empty). An empty value yields
    ``(False, [])``. Raises ``ValueError`` for malformed input.
    """
    if not isinstance(value, str):
        raise ValueError("entity-tag list must be a string")
    text = value.strip(" \t")
    if not text:
        return False, []
    if text == _WILDCARD:
        return True, []
    tags: List[ETag] = []
    for part in text.split(","):
        candidate = part.strip(" \t")
        if not candidate:
            raise ValueError(f"empty element in entity-tag list: {value!r}")
        tags.append(parse_etag(candidate))
    return False, tags


def strong_compare(left: ETag, right: ETag) -> bool:
    """Strong comparison: both tags must be strong and byte-identical."""
    if left.weak or right.weak:
        return False
    return left.opaque == right.opaque


def weak_compare(left: ETag, right: ETag) -> bool:
    """Weak comparison: opaque tags are equal regardless of weakness."""
    return left.opaque == right.opaque


def evaluate_if_none_match(
    header_value: str,
    current: Optional[ETag | str],
) -> bool:
    """Evaluate an ``If-None-Match`` header value.

    Returns ``True`` when the request should be treated as a cache hit, i.e.
    when the condition evaluates to *false* (RFC 9110: the server must not
    perform the method). ``If-None-Match`` uses the weak comparison function.

    ``current`` is the entity-tag of the selected representation, or ``None``
    when no representation exists. A missing header (``None`` or empty) never
    matches.
    """
    if header_value is None:
        return False
    wildcard, tags = parse_etag_list(header_value)
    if wildcard:
        return current is not None
    if current is None:
        return False
    current_tag = parse_etag(current) if isinstance(current, str) else current
    return any(weak_compare(tag, current_tag) for tag in tags)
