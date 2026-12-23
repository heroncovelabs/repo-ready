"""Evaluate HTTP ``If-Match`` and ``If-None-Match`` preconditions (RFC 9110).

Pure standard library.  :func:`evaluate_preconditions` takes the request
method, the resource's current ETag (``None`` when the resource does not
exist) and the raw header values, and returns a :class:`PreconditionDecision`
carrying the exact HTTP status:

- ``If-Match`` is checked first, with the *strong* comparison.  An absent
  header passes.  ``*`` passes when the resource exists.  A list passes when
  one of its entity-tags is strongly equal to the current ETag.  Otherwise the
  decision is ``412 Precondition Failed``.
- ``If-None-Match`` is checked second, with the *weak* comparison.  An absent
  header passes.  ``*`` matches when the resource exists.  A list matches when
  one of its entity-tags is weakly equal to the current ETag.  On a match a
  ``GET`` or ``HEAD`` request gets ``304 Not Modified`` and any other method
  gets ``412 Precondition Failed``.
- Otherwise the decision is ``200 OK`` with reason ``proceed``.

Malformed ETags, header lists, empty values and invalid methods raise
:class:`ValueError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ANY",
    "SAFE_METHODS",
    "ETag",
    "PreconditionDecision",
    "evaluate_preconditions",
    "parse_entity_tag",
    "parse_precondition_header",
]

#: The wildcard value accepted by ``If-Match`` and ``If-None-Match``.
ANY = "*"

#: Methods for which an ``If-None-Match`` match yields ``304``.
SAFE_METHODS = frozenset({"GET", "HEAD"})

_OPAQUE = r'"[\x21\x23-\x7e\x80-\xff]*"'
_ETAG_RE = re.compile(r"(W/)?" + _OPAQUE)
_LIST_RE = re.compile(
    r"[ \t]*(?:W/)?" + _OPAQUE + r"[ \t]*(?:,[ \t]*(?:W/)?" + _OPAQUE + r"[ \t]*)*"
)
_METHOD_RE = re.compile(r"[A-Za-z]+")


@dataclass(frozen=True)
class ETag:
    """A parsed entity-tag: the opaque value without quotes, and weakness."""

    opaque: str
    weak: bool = False


@dataclass(frozen=True)
class PreconditionDecision:
    """The outcome of the preconditions: an HTTP status and a short reason.

    ``reason`` is one of ``proceed``, ``if-match-failed`` or
    ``if-none-match-matched``.
    """

    status: int
    reason: str


def parse_entity_tag(value: str) -> ETag:
    """Parse one entity-tag such as ``"abc"`` or ``W/"abc"``.

    Raises :class:`ValueError` for non-strings and malformed tags.
    """
    if not isinstance(value, str):
        raise ValueError(f"entity tag must be a string, got {value!r}")
    match = _ETAG_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"malformed entity tag: {value!r}")
    return ETag(opaque=match.group(0)[match.group(0).index('"') + 1 : -1], weak=match.group(1) is not None)


def parse_precondition_header(value: str) -> str | tuple[ETag, ...]:
    """Parse an ``If-Match`` / ``If-None-Match`` value.

    Returns ``"*"`` for the wildcard, otherwise a tuple of :class:`ETag` in
    header order.  Raises :class:`ValueError` for non-strings, empty values
    and malformed lists (including ``*`` mixed with other tags).
    """
    if not isinstance(value, str):
        raise ValueError(f"precondition header must be a string, got {value!r}")
    text = value.strip(" \t")
    if not text:
        raise ValueError("precondition header is empty")
    if text == ANY:
        return ANY
    if _LIST_RE.fullmatch(text) is None:
        raise ValueError(f"malformed entity-tag list: {value!r}")
    return tuple(
        ETag(opaque=m.group(0)[m.group(0).index('"') + 1 : -1], weak=m.group(1) is not None)
        for m in _ETAG_RE.finditer(text)
    )


def _normalise_method(method: str) -> str:
    if not isinstance(method, str) or _METHOD_RE.fullmatch(method) is None:
        raise ValueError(f"method must be an alphabetic token, got {method!r}")
    return method.upper()


def _strong_match(a: ETag, b: ETag) -> bool:
    return not a.weak and not b.weak and a.opaque == b.opaque


def _weak_match(a: ETag, b: ETag) -> bool:
    return a.opaque == b.opaque


def _if_match_passes(condition: str | tuple[ETag, ...], current: ETag | None) -> bool:
    if isinstance(condition, str):
        return current is not None
    if current is None:
        return False
    return any(_strong_match(item, current) for item in condition)


def _if_none_match_matches(condition: str | tuple[ETag, ...], current: ETag | None) -> bool:
    if current is None:
        return False
    if isinstance(condition, str):
        return True
    return any(_weak_match(item, current) for item in condition)


def evaluate_preconditions(
    method: str,
    current_etag: str | None,
    if_match: str | None = None,
    if_none_match: str | None = None,
) -> PreconditionDecision:
    """Return the status decision for a request against the current resource.

    ``current_etag`` is the resource's entity-tag text, or ``None`` when the
    resource does not exist.  ``if_match`` and ``if_none_match`` are the raw
    header values, or ``None`` when the header is absent.
    """
    verb = _normalise_method(method)
    current = None if current_etag is None else parse_entity_tag(current_etag)
    if if_match is not None:
        condition = parse_precondition_header(if_match)
        if not _if_match_passes(condition, current):
            return PreconditionDecision(412, "if-match-failed")
    if if_none_match is not None:
        condition = parse_precondition_header(if_none_match)
        if _if_none_match_matches(condition, current):
            status = 304 if verb in SAFE_METHODS else 412
            return PreconditionDecision(status, "if-none-match-matched")
    return PreconditionDecision(200, "proceed")
