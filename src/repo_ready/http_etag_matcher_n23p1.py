"""Parse HTTP entity tags and evaluate ``If-None-Match`` (RFC 9110).

Pure standard library. An entity tag is ``"opaque"`` (strong) or ``W/"opaque"``
(weak). The ``W/`` prefix is case-sensitive, and the opaque part may contain
``!``, ``#`` through ``~`` and obs-text (U+0080 through U+00FF). Backslashes are
ordinary characters: entity tags have no escape sequences.

- ``strong_compare``: both tags are strong and their opaque parts are equal.
- ``weak_compare``: the opaque parts are equal, whether or not either is weak.
- ``evaluate_if_none_match``: the precondition result, using weak comparison.

Malformed text raises ``ETagError``; arguments of the wrong type raise
``TypeError``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ETag",
    "ETagError",
    "evaluate_if_none_match",
    "parse_etag",
    "parse_if_none_match",
    "strong_compare",
    "weak_compare",
]

_OPAQUE = r"[\x21\x23-\x7e\x80-\xff]*"
_OPAQUE_RE = re.compile(_OPAQUE)
_ETAG_RE = re.compile(rf'(W/)?"({_OPAQUE})"')
_OWS = " \t"


class ETagError(ValueError):
    """Raised for a malformed entity tag or ``If-None-Match`` value."""


@dataclass(frozen=True)
class ETag:
    """An entity tag: the unquoted ``opaque`` value and its weakness flag."""

    opaque: str
    weak: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.opaque, str):
            raise TypeError("opaque must be a str")
        if not isinstance(self.weak, bool):
            raise TypeError("weak must be a bool")
        if _OPAQUE_RE.fullmatch(self.opaque) is None:
            raise ETagError(f"invalid character in opaque tag: {self.opaque!r}")

    def __str__(self) -> str:
        prefix = "W/" if self.weak else ""
        return f'{prefix}"{self.opaque}"'


def parse_etag(value: str) -> ETag:
    """Parse exactly one entity tag, with no surrounding whitespace."""
    if not isinstance(value, str):
        raise TypeError("entity tag must be a str")
    match = _ETAG_RE.fullmatch(value)
    if match is None:
        raise ETagError(f"malformed entity tag: {value!r}")
    return ETag(opaque=match.group(2), weak=match.group(1) is not None)


def _coerce(tag: ETag | str) -> ETag:
    return tag if isinstance(tag, ETag) else parse_etag(tag)


def strong_compare(first: ETag | str, second: ETag | str) -> bool:
    """Return True when neither tag is weak and the opaque parts are equal."""
    left, right = _coerce(first), _coerce(second)
    return not left.weak and not right.weak and left.opaque == right.opaque


def weak_compare(first: ETag | str, second: ETag | str) -> bool:
    """Return True when the opaque parts are equal, ignoring weakness."""
    return _coerce(first).opaque == _coerce(second).opaque


def _skip_ows(value: str, position: int) -> int:
    while position < len(value) and value[position] in _OWS:
        position += 1
    return position


def parse_if_none_match(header: str) -> tuple[ETag, ...] | None:
    """Parse an ``If-None-Match`` field value.

    Returns ``None`` for the wildcard ``*``, otherwise the listed tags in header
    order (duplicates kept). Empty list elements are ignored, so a blank value
    yields ``()``. Commas inside a quoted tag belong to the tag.

    Raises ``ETagError`` for a malformed tag, a missing comma between tags, or
    ``*`` combined with anything else.
    """
    if not isinstance(header, str):
        raise TypeError("If-None-Match value must be a str")
    if header.strip(_OWS) == "*":
        return None

    tags: list[ETag] = []
    position = _skip_ows(header, 0)
    while position < len(header):
        if header[position] != ",":
            match = _ETAG_RE.match(header, position)
            if match is None:
                raise ETagError(f"malformed If-None-Match value: {header!r}")
            tags.append(ETag(opaque=match.group(2), weak=match.group(1) is not None))
            position = _skip_ows(header, match.end())
            if position == len(header):
                break
            if header[position] != ",":
                raise ETagError(f"malformed If-None-Match value: {header!r}")
        position = _skip_ows(header, position + 1)
    return tuple(tags)


def evaluate_if_none_match(header: str, current: ETag | str | None) -> bool:
    """Evaluate the ``If-None-Match`` precondition.

    ``current`` is the entity tag of the selected representation, or ``None``
    when there is no current representation.

    Returns False when the precondition fails (``*`` with a current
    representation, or a listed tag weakly matching ``current``), in which case
    a server answers 304 for GET/HEAD and 412 otherwise. Returns True when the
    request should proceed. Both arguments are validated in every case.
    """
    tags = parse_if_none_match(header)
    if current is None:
        return True
    selected = _coerce(current)
    if tags is None:
        return False
    return not any(weak_compare(tag, selected) for tag in tags)
