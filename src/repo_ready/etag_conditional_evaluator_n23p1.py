"""Evaluate HTTP If-Match / If-None-Match preconditions against a current ETag.

Pure standard library, following RFC 9110 sections 8.8.3 and 13. The decision
is one of three status codes:

- ``200``: preconditions do not block the request; carry out the method as
  usual (the final success status is the caller's choice).
- ``304``: ``If-None-Match`` is false for a ``GET`` or ``HEAD`` request.
- ``412``: ``If-Match`` is false, or ``If-None-Match`` is false for any other
  method.

``If-Match`` is evaluated first and uses strong comparison; ``If-None-Match``
uses weak comparison. ``*`` matches any existing representation. A current
ETag of ``None`` means the resource has no current representation. Both
preconditions are ignored for ``CONNECT``, ``OPTIONS`` and ``TRACE``.

A header value of ``None`` means the header is absent. Repeated header lines
must be joined with commas by the caller. An empty list matches nothing.
Malformed values raise ``ValueError`` rather than being guessed at.
"""

from __future__ import annotations

import re

__all__ = ["evaluate_preconditions"]

_ENTITY_TAG = r'(W/)?("[\x21\x23-\x7e\x80-\xff]*")'
_ENTITY_TAG_RE = re.compile(_ENTITY_TAG)
_LIST_ELEMENT_RE = re.compile(rf"[ \t]*(?:{_ENTITY_TAG}[ \t]*)?(,|\Z)")
_IGNORED_METHODS = frozenset({"CONNECT", "OPTIONS", "TRACE"})

# An entity tag as (is_weak, quoted opaque tag).
_Tag = tuple[bool, str]


def _parse_etag(value: str) -> _Tag:
    match = _ENTITY_TAG_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"malformed current ETag: {value!r}")
    return match.group(1) is not None, match.group(2)


def _parse_condition(name: str, value: str) -> list[_Tag] | None:
    """Return the listed entity tags, or ``None`` for the ``*`` wildcard."""
    if value.strip(" \t") == "*":
        return None
    tags: list[_Tag] = []
    position = 0
    while True:
        match = _LIST_ELEMENT_RE.match(value, position)
        if match is None:
            raise ValueError(f"malformed {name} header: {value!r}")
        weak, opaque, separator = match.groups()
        if opaque is not None:
            tags.append((weak is not None, opaque))
        if not separator:
            return tags
        position = match.end()


def evaluate_preconditions(
    method: str,
    current_etag: str | None,
    if_match: str | None = None,
    if_none_match: str | None = None,
) -> int:
    """Return ``200``, ``304`` or ``412`` for a conditional request.

    ``method`` is case-sensitive, as in HTTP. ``current_etag`` is the field
    form, including quotes and any ``W/`` prefix.
    """
    if method in _IGNORED_METHODS:
        return 200

    current = None if current_etag is None else _parse_etag(current_etag)

    if if_match is not None:
        tags = _parse_condition("If-Match", if_match)
        if current is None:
            return 412
        # Strong comparison: neither side may be weak.
        current_weak, current_opaque = current
        if tags is not None and (current_weak or (False, current_opaque) not in tags):
            return 412

    if if_none_match is not None:
        tags = _parse_condition("If-None-Match", if_none_match)
        # Weak comparison: only the opaque tags are compared.
        if current is not None and (
            tags is None or any(opaque == current[1] for _, opaque in tags)
        ):
            return 304 if method in ("GET", "HEAD") else 412

    return 200
