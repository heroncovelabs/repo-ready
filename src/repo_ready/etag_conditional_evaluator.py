"""Evaluate HTTP ``If-Match`` and ``If-None-Match`` preconditions (RFC 9110).

Pure standard library.  :func:`evaluate_preconditions` compares the two request
header values with the current ETag of the target resource and returns a
:class:`PreconditionDecision` whose ``status`` is:

- ``200``: the preconditions do not block the request, so perform the method
  (the caller still picks the actual success status, such as 201 or 204);
- ``304``: ``If-None-Match`` matched on a ``GET`` or ``HEAD`` request;
- ``412``: ``If-Match`` did not match, or ``If-None-Match`` matched on any
  other method.

The rules follow RFC 9110 sections 8.8.3 and 13:

- ``If-Match`` is evaluated first and uses strong comparison, so a weak tag
  never matches.  ``If-None-Match`` uses weak comparison.
- ``*`` matches any existing representation.  A ``current_etag`` of ``None``
  means there is none, so ``If-Match`` fails and ``If-None-Match`` passes.
- A header argument of ``None`` means the header is absent.  A present but
  empty list matches nothing.  Repeated header lines must be joined with
  commas by the caller.
- ``CONNECT``, ``OPTIONS`` and ``TRACE`` ignore preconditions.  Method names
  are case-sensitive.

Malformed header values and ETags raise :class:`ValueError`.  Call this only
when the request would otherwise succeed (or fail with 412); authentication,
routing and similar errors take precedence over preconditions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "EntityTag",
    "PreconditionDecision",
    "evaluate_preconditions",
    "parse_etag",
    "parse_etag_list",
]

_OWS = " \t"
_ETAG = r'(W/)?"([\x21\x23-\x7e\x80-\xff]*)"'
_ETAG_RE = re.compile(_ETAG)
# One list element, possibly empty.  Commas may appear inside the quotes, so
# the list cannot simply be split on them.
_ELEMENT_RE = re.compile(rf"[ \t]*(?:{_ETAG}[ \t]*)?")

_IGNORING_METHODS = frozenset({"CONNECT", "OPTIONS", "TRACE"})
_NOT_MODIFIED_METHODS = frozenset({"GET", "HEAD"})


@dataclass(frozen=True)
class EntityTag:
    """A parsed entity tag; ``opaque`` excludes the surrounding quotes."""

    opaque: str
    weak: bool = False


@dataclass(frozen=True)
class PreconditionDecision:
    """The status to act on and, unless it is 200, the header that caused it."""

    status: int
    failed_header: str | None = None


def parse_etag(value: str) -> EntityTag:
    """Parse a single entity tag such as ``"abc"`` or ``W/"abc"``."""
    match = _ETAG_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"invalid entity tag: {value!r}")
    return EntityTag(opaque=match.group(2), weak=match.group(1) is not None)


def parse_etag_list(value: str) -> tuple[EntityTag, ...] | None:
    """Parse an ``If-Match``/``If-None-Match`` value; ``None`` stands for ``*``."""
    if value.strip(_OWS) == "*":
        return None
    tags: list[EntityTag] = []
    position = 0
    while True:
        match = _ELEMENT_RE.match(value, position)
        if match.group(2) is not None:
            tags.append(EntityTag(opaque=match.group(2), weak=match.group(1) is not None))
        position = match.end()
        if position == len(value):
            return tuple(tags)
        if value[position] != ",":
            raise ValueError(f"invalid entity tag list: {value!r}")
        position += 1


def _matches(
    listed: tuple[EntityTag, ...] | None, current: EntityTag | None, *, strong: bool
) -> bool:
    if current is None:
        return False
    if listed is None:
        return True
    return any(
        tag.opaque == current.opaque and not (strong and (tag.weak or current.weak))
        for tag in listed
    )


def evaluate_preconditions(
    method: str,
    current_etag: str | None,
    *,
    if_match: str | None = None,
    if_none_match: str | None = None,
) -> PreconditionDecision:
    """Decide whether ``method`` may proceed against ``current_etag``.

    ``current_etag`` is the full entity tag including quotes (and ``W/`` when
    weak), or ``None`` when the resource has no current representation.  Every
    supplied value is validated before any decision is made.
    """
    if method in _IGNORING_METHODS:
        return PreconditionDecision(200)
    current = None if current_etag is None else parse_etag(current_etag)
    match_tags = None if if_match is None else parse_etag_list(if_match)
    none_match_tags = None if if_none_match is None else parse_etag_list(if_none_match)

    if if_match is not None and not _matches(match_tags, current, strong=True):
        return PreconditionDecision(412, "If-Match")
    if if_none_match is not None and _matches(none_match_tags, current, strong=False):
        status = 304 if method in _NOT_MODIFIED_METHODS else 412
        return PreconditionDecision(status, "If-None-Match")
    return PreconditionDecision(200)
