"""Evaluate ``If-Match`` and ``If-None-Match`` preconditions (RFC 9110 section 13).

Pure standard library. ``evaluate_preconditions`` compares the two request
headers with the current ETag of the target resource and returns one status:

- ``200``: no precondition blocks the request; continue normal processing. The
  final success status (for example 201 or 204) remains the caller's choice.
- ``304``: ``If-None-Match`` matched on ``GET`` or ``HEAD``.
- ``400``: a header value is syntactically invalid.
- ``412``: ``If-Match`` failed, or ``If-None-Match`` matched on another method.

``If-Match`` is evaluated first, using strong comparison. ``If-None-Match`` is
evaluated second, using weak comparison. ``CONNECT``, ``OPTIONS`` and ``TRACE``
ignore both headers. Method names are case-sensitive.

A header value of ``None`` means the header is absent. A header sent on several
field lines must be joined with commas by the caller. ``current_etag`` is
``None`` when the resource has no current representation. A resource that
exists but has no ETag cannot be described through this interface.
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

# entity-tag = [ "W/" ] DQUOTE *etagc DQUOTE
_ETAG = r'(W/)?"([\x21\x23-\x7e\x80-\xff]*)"'
_ETAG_RE = re.compile(_ETAG)
# One list element, possibly empty, followed by a comma or the end of the value.
_ELEMENT_RE = re.compile(r"[ \t]*(?:" + _ETAG + r"[ \t]*)?(,|\Z)")
_IGNORING_METHODS = frozenset({"CONNECT", "OPTIONS", "TRACE"})


@dataclass(frozen=True)
class EntityTag:
    """A parsed entity tag. ``opaque`` excludes the surrounding quotes."""

    opaque: str
    weak: bool = False


@dataclass(frozen=True)
class PreconditionDecision:
    """The status decision and the header that caused it, if any."""

    status: int
    header: str | None = None

    @property
    def proceed(self) -> bool:
        return self.status == 200


def parse_etag(value: str) -> EntityTag | None:
    """Return the :class:`EntityTag` for ``value``, or ``None`` if malformed."""
    match = _ETAG_RE.fullmatch(value)
    if match is None:
        return None
    return EntityTag(opaque=match[2], weak=match[1] is not None)


def parse_etag_list(value: str) -> str | tuple[EntityTag, ...] | None:
    """Parse an ``If-Match`` or ``If-None-Match`` field value.

    Return ``"*"`` for the wildcard, a non-empty tuple of tags for a valid list,
    or ``None`` if the value is malformed. Empty list elements are skipped, and
    commas inside a quoted tag are part of the tag.
    """
    if value.strip(" \t") == "*":
        return "*"
    tags: list[EntityTag] = []
    position = 0
    while True:
        match = _ELEMENT_RE.match(value, position)
        if match is None:
            return None
        if match[2] is not None:
            tags.append(EntityTag(opaque=match[2], weak=match[1] is not None))
        if not match[3]:
            return tuple(tags) or None
        position = match.end()


def _matches(
    condition: str | tuple[EntityTag, ...],
    current: EntityTag | None,
    *,
    strong: bool,
) -> bool:
    if current is None:
        return False
    if condition == "*":
        return True
    return any(
        tag.opaque == current.opaque and not (strong and (tag.weak or current.weak))
        for tag in condition
    )


def evaluate_preconditions(
    method: str,
    current_etag: str | None,
    *,
    if_match: str | None = None,
    if_none_match: str | None = None,
) -> PreconditionDecision:
    """Decide the status for a conditional request.

    Raise ``ValueError`` if ``current_etag`` is not ``None`` and is not a valid
    entity tag, since that is a server-side error rather than a client one.
    """
    current = None
    if current_etag is not None:
        current = parse_etag(current_etag)
        if current is None:
            raise ValueError(f"invalid current ETag: {current_etag!r}")

    if method in _IGNORING_METHODS:
        return PreconditionDecision(200)

    conditions: dict[str, str | tuple[EntityTag, ...]] = {}
    for header, value in (("If-Match", if_match), ("If-None-Match", if_none_match)):
        if value is None:
            continue
        parsed = parse_etag_list(value)
        if parsed is None:
            return PreconditionDecision(400, header)
        conditions[header] = parsed

    if "If-Match" in conditions and not _matches(
        conditions["If-Match"], current, strong=True
    ):
        return PreconditionDecision(412, "If-Match")

    if "If-None-Match" in conditions and _matches(
        conditions["If-None-Match"], current, strong=False
    ):
        status = 304 if method in ("GET", "HEAD") else 412
        return PreconditionDecision(status, "If-None-Match")

    return PreconditionDecision(200)
