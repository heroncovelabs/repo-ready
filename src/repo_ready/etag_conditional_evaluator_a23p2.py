"""Evaluate HTTP ``If-Match`` / ``If-None-Match`` preconditions.

``evaluate_preconditions`` follows the evaluation order of RFC 9110
section 13.2.2 for the two entity-tag based preconditions:

1. When ``If-Match`` is present it is evaluated first using the *strong*
   comparison function.  ``*`` matches any existing representation.  A false
   condition yields ``412 Precondition Failed``.
2. When ``If-None-Match`` is present it is evaluated next using the *weak*
   comparison function.  ``*`` matches any existing representation.  A false
   condition yields ``304 Not Modified`` for ``GET``/``HEAD`` and
   ``412 Precondition Failed`` for every other method.
3. Otherwise the request proceeds (``200``).

The current entity tag is ``None`` when the target resource has no current
representation.  Malformed header values, entity tags and methods raise
:class:`ValueError`; arguments of the wrong type raise :class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "EntityTag",
    "PreconditionDecision",
    "evaluate_preconditions",
    "parse_entity_tag",
    "parse_etag_list",
    "strong_match",
    "weak_match",
]

STATUS_PROCEED = 200
STATUS_NOT_MODIFIED = 304
STATUS_PRECONDITION_FAILED = 412

_SAFE_METHODS = frozenset({"GET", "HEAD"})
_TOKEN_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_ENTITY_TAG_RE = re.compile(r'(W/)?"([\x21\x23-\x7e\x80-\xff]*)"')
_OWS = " \t"


@dataclass(frozen=True)
class EntityTag:
    """A parsed entity tag: its opaque value and whether it is weak."""

    opaque: str
    weak: bool = False

    def __str__(self) -> str:
        return f'{"W/" if self.weak else ""}"{self.opaque}"'


@dataclass(frozen=True)
class PreconditionDecision:
    """The outcome of precondition evaluation."""

    status: int
    reason: str

    @property
    def proceed(self) -> bool:
        return self.status == STATUS_PROCEED


def strong_match(a: EntityTag, b: EntityTag) -> bool:
    """Return ``True`` when both tags are strong and their opaque values match."""
    return not a.weak and not b.weak and a.opaque == b.opaque


def weak_match(a: EntityTag, b: EntityTag) -> bool:
    """Return ``True`` when the opaque values match, ignoring weakness."""
    return a.opaque == b.opaque


def parse_entity_tag(value: str) -> EntityTag:
    """Parse a single entity tag such as ``"abc"`` or ``W/"abc"``."""
    if not isinstance(value, str):
        raise TypeError(f"entity tag must be a str, got {type(value).__name__}")
    match = _ENTITY_TAG_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"invalid entity tag: {value!r}")
    return EntityTag(opaque=match.group(2), weak=match.group(1) is not None)


def parse_etag_list(header: str) -> tuple[EntityTag, ...] | None:
    """Parse an ``If-Match``/``If-None-Match`` field value.

    Returns ``None`` for the wildcard ``*`` and otherwise the entity tags in
    header order.  Empty list elements are tolerated as RFC 9110 section
    5.6.1 requires, but a value without any entity tag is rejected.
    """
    if not isinstance(header, str):
        raise TypeError(f"header value must be a str, got {type(header).__name__}")
    stripped = header.strip(_OWS)
    if stripped == "*":
        return None

    tags: list[EntityTag] = []
    pos = 0
    length = len(header)
    while True:
        while pos < length and header[pos] in _OWS:
            pos += 1
        if pos < length and header[pos] == ",":
            pos += 1
            continue
        if pos >= length:
            break
        match = _ENTITY_TAG_RE.match(header, pos)
        if match is None:
            raise ValueError(f"invalid entity tag list at offset {pos}: {header!r}")
        tags.append(EntityTag(opaque=match.group(2), weak=match.group(1) is not None))
        pos = match.end()
        while pos < length and header[pos] in _OWS:
            pos += 1
        if pos < length and header[pos] != ",":
            raise ValueError(f"expected ',' at offset {pos}: {header!r}")

    if not tags:
        raise ValueError(f"entity tag list is empty: {header!r}")
    return tuple(tags)


def _matches(
    condition: tuple[EntityTag, ...] | None,
    current: EntityTag | None,
    *,
    strong: bool,
) -> bool:
    if current is None:
        return False
    if condition is None:
        return True
    compare = strong_match if strong else weak_match
    return any(compare(tag, current) for tag in condition)


def evaluate_preconditions(
    method: str,
    current_etag: str | None,
    if_match: str | None = None,
    if_none_match: str | None = None,
) -> PreconditionDecision:
    """Decide the response status for the request's entity-tag preconditions.

    ``current_etag`` is the selected representation's entity tag (for example
    ``'"v1"'`` or ``'W/"v1"'``) or ``None`` when the resource does not exist.
    ``if_match`` and ``if_none_match`` are the raw header field values, or
    ``None`` when the header is absent.
    """
    if not isinstance(method, str):
        raise TypeError(f"method must be a str, got {type(method).__name__}")
    if not _TOKEN_RE.fullmatch(method):
        raise ValueError(f"invalid HTTP method: {method!r}")
    if current_etag is not None and not isinstance(current_etag, str):
        raise TypeError(
            f"current_etag must be a str or None, got {type(current_etag).__name__}"
        )

    current = None if current_etag is None else parse_entity_tag(current_etag)
    match_condition = None if if_match is None else parse_etag_list(if_match)
    none_match_condition = (
        None if if_none_match is None else parse_etag_list(if_none_match)
    )

    if if_match is not None and not _matches(match_condition, current, strong=True):
        return PreconditionDecision(
            STATUS_PRECONDITION_FAILED, "If-Match did not match the current entity tag"
        )

    if if_none_match is not None and _matches(
        none_match_condition, current, strong=False
    ):
        # Method names are case-sensitive (RFC 9110 section 9.1).
        if method in _SAFE_METHODS:
            return PreconditionDecision(
                STATUS_NOT_MODIFIED, "If-None-Match matched the current entity tag"
            )
        return PreconditionDecision(
            STATUS_PRECONDITION_FAILED, "If-None-Match matched the current entity tag"
        )

    return PreconditionDecision(STATUS_PROCEED, "all preconditions passed")
