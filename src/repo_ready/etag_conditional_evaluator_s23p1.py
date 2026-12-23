"""Evaluate HTTP ``If-Match`` and ``If-None-Match`` against a current ETag.

Pure standard library, following RFC 9110 sections 8.8.3 and 13.
:func:`evaluate_preconditions` returns a :class:`PreconditionDecision` whose
``status`` is exactly one of:

``200``
    No precondition failed: carry on with the request.  The final response
    code (200, 201, 204, ...) is the caller's to choose.
``304``
    ``If-None-Match`` failed for ``GET`` or ``HEAD``.
``412``
    ``If-Match`` failed, or ``If-None-Match`` failed for any other method.

``If-Match`` is evaluated first, using strong comparison (a weak tag never
matches).  ``If-None-Match`` is evaluated only if ``If-Match`` is absent or
passes, using weak comparison (``W/`` is ignored).  ``CONNECT``, ``OPTIONS``
and ``TRACE`` ignore both headers.

``current_etag`` is ``None`` when the resource has no current representation,
so ``*`` and listed tags match nothing.  Resources that exist without an ETag
are not modelled.  RFC 9110 also has servers ignore preconditions when the
request would fail anyway (a ``GET`` of a missing resource stays ``404``);
that check belongs to the caller, as do the date-based and ``If-Range``
headers.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["PreconditionDecision", "evaluate_preconditions"]

_ENTITY_TAG = r'(?:W/)?"[\x21\x23-\x7e\x80-\xff]*"'
_SINGLE_TAG = re.compile(_ENTITY_TAG)
# One list element, possibly empty, up to and including its comma.
_LIST_ELEMENT = re.compile(rf"[ \t]*(?:({_ENTITY_TAG})[ \t]*)?(?:,|\Z)")

_IGNORING_METHODS = frozenset({"CONNECT", "OPTIONS", "TRACE"})
_NOT_MODIFIED_METHODS = frozenset({"GET", "HEAD"})


@dataclass(frozen=True)
class PreconditionDecision:
    """The outcome of evaluating a request's preconditions.

    ``failed_header`` is ``"If-Match"`` or ``"If-None-Match"`` when ``status``
    is 304 or 412, and ``None`` when it is 200.
    """

    status: int
    failed_header: str | None = None

    @property
    def proceed(self) -> bool:
        return self.failed_header is None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _parse_field(value: str, header: str) -> list[str] | None:
    """Return the entity tags listed in ``value``, or ``None`` for ``*``."""
    if value.strip(" \t") == "*":
        return None
    tags: list[str] = []
    position = 0
    while position < len(value):
        match = _LIST_ELEMENT.match(value, position)
        if match is None:
            raise ValueError(f"malformed {header} header: {value!r}")
        if match[1] is not None:
            tags.append(match[1])
        position = match.end()
    return tags


def _strong_match(tag: str, current: str) -> bool:
    return tag == current and not tag.startswith("W/")


def _weak_match(tag: str, current: str) -> bool:
    return tag.removeprefix("W/") == current.removeprefix("W/")


def evaluate_preconditions(
    method: str,
    current_etag: str | None,
    *,
    if_match: str | None = None,
    if_none_match: str | None = None,
) -> PreconditionDecision:
    """Decide the status for a conditional request.

    Args:
        method: The request method, in any letter case.
        current_etag: The current representation's entity tag as sent on the
            wire (``'"v1"'`` or ``'W/"v1"'``), or ``None`` if there is none.
        if_match: The ``If-Match`` field value, or ``None`` if not sent.
            Join repeated field lines with commas.
        if_none_match: The ``If-None-Match`` field value, likewise.

    Returns:
        The decision.  An empty header value is an empty list: it fails
        ``If-Match`` and passes ``If-None-Match``.

    Raises:
        ValueError: When ``current_etag`` is not an entity tag, or a header
            that applies to ``method`` is malformed.  Both headers are checked
            before either is evaluated.
    """
    if current_etag is not None and _SINGLE_TAG.fullmatch(current_etag) is None:
        raise ValueError(f"current_etag is not an entity tag: {current_etag!r}")

    method = method.upper()
    if method in _IGNORING_METHODS:
        return PreconditionDecision(200)

    match_tags = None if if_match is None else _parse_field(if_match, "If-Match")
    none_match_tags = None if if_none_match is None else _parse_field(if_none_match, "If-None-Match")

    if if_match is not None:
        matched = current_etag is not None and (
            match_tags is None or any(_strong_match(tag, current_etag) for tag in match_tags)
        )
        if not matched:
            return PreconditionDecision(412, "If-Match")

    if if_none_match is not None:
        matched = current_etag is not None and (
            none_match_tags is None or any(_weak_match(tag, current_etag) for tag in none_match_tags)
        )
        if matched:
            status = 304 if method in _NOT_MODIFIED_METHODS else 412
            return PreconditionDecision(status, "If-None-Match")

    return PreconditionDecision(200)
