"""HTTP entity-tag parsing, comparison and ``If-None-Match`` evaluation.

Follows RFC 9110: entity-tag syntax and comparison functions (section 8.8.3)
and the ``If-None-Match`` precondition (section 13.1.2)::

    entity-tag    = [ "W/" ] DQUOTE *etagc DQUOTE
    etagc         = %x21 / %x23-7E / obs-text (%x80-FF)
    If-None-Match = "*" / #entity-tag

The ``W/`` prefix is case-sensitive, backslash is an ordinary character (there
is no quoted-pair escaping) and a comma may appear inside an opaque tag, so
lists are scanned tag by tag rather than split on commas.  Malformed input
raises ``ValueError``.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ETag",
    "if_none_match",
    "parse_etag",
    "parse_if_none_match",
    "strong_compare",
    "weak_compare",
]

_OWS = " \t"
_OPAQUE_PATTERN = r"[\x21\x23-\x7e\x80-\xff]*"
_OPAQUE_RE = re.compile(_OPAQUE_PATTERN)
_ETAG_RE = re.compile(rf'(W/)?"({_OPAQUE_PATTERN})"')


@dataclass(frozen=True)
class ETag:
    """A parsed entity tag.

    ``opaque`` is the text between the double quotes and ``weak`` records the
    ``W/`` prefix.  ``==`` tests that both fields are identical; use
    :func:`strong_compare` or :func:`weak_compare` for HTTP matching.
    ``str()`` returns the header form.
    """

    opaque: str
    weak: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.opaque, str) or not _OPAQUE_RE.fullmatch(self.opaque):
            raise ValueError("opaque tag contains characters not allowed in an ETag")
        if not isinstance(self.weak, bool):
            raise ValueError("weak must be a bool")

    def __str__(self) -> str:
        prefix = "W/" if self.weak else ""
        return f'{prefix}"{self.opaque}"'


def parse_etag(value: str) -> ETag:
    """Parse one entity tag such as ``"abc"`` or ``W/"abc"``.

    Surrounding spaces and tabs are ignored.
    """
    if not isinstance(value, str):
        raise ValueError("ETag must be a string")
    match = _ETAG_RE.fullmatch(value.strip(_OWS))
    if match is None:
        raise ValueError(f"invalid ETag: {value!r}")
    return ETag(match.group(2), weak=match.group(1) is not None)


def strong_compare(left: ETag | str, right: ETag | str) -> bool:
    """Return True if both tags are strong and their opaque tags are identical."""
    first, second = _coerce(left), _coerce(right)
    return not first.weak and not second.weak and first.opaque == second.opaque


def weak_compare(left: ETag | str, right: ETag | str) -> bool:
    """Return True if the opaque tags are identical, ignoring weakness."""
    return _coerce(left).opaque == _coerce(right).opaque


def parse_if_none_match(header: str) -> tuple[ETag, ...] | None:
    """Parse an ``If-None-Match`` field value.

    Returns ``None`` for the wildcard ``*``; otherwise the listed tags in
    order.  Empty list elements are ignored, so a blank value yields ``()``.
    The wildcard cannot be combined with other list members.
    """
    if not isinstance(header, str):
        raise ValueError("If-None-Match must be a string")
    if header.strip(_OWS) == "*":
        return None
    tags: list[ETag] = []
    position = 0
    length = len(header)
    needs_comma = False
    while position < length:
        char = header[position]
        if char in _OWS:
            position += 1
        elif char == ",":
            needs_comma = False
            position += 1
        else:
            match = _ETAG_RE.match(header, position)
            if match is None or needs_comma:
                raise ValueError(f"invalid If-None-Match: {header!r}")
            tags.append(ETag(match.group(2), weak=match.group(1) is not None))
            needs_comma = True
            position = match.end()
    return tuple(tags)


def if_none_match(
    header: str | None,
    current: ETag | str | None,
    *,
    exists: bool | None = None,
) -> bool:
    """Evaluate the ``If-None-Match`` precondition.

    Returns True when the condition holds, so the request should be performed,
    and False when it fails: the server then answers ``304 Not Modified`` to
    GET or HEAD and ``412 Precondition Failed`` to other methods.

    ``header`` is the field value, or ``None`` if the request has none.
    ``current`` is the ETag of the current representation, or ``None`` if it
    has none.  ``exists`` says whether a current representation exists and
    defaults to ``current is not None``; pass ``exists=True`` for a resource
    that has no ETag so that ``*`` still matches it.  Tags are matched with
    the weak comparison.
    """
    tag = None if current is None else _coerce(current)
    if exists is None:
        exists = tag is not None
    elif not exists and tag is not None:
        raise ValueError("a missing representation cannot have an ETag")
    if header is None:
        return True
    candidates = parse_if_none_match(header)
    if candidates is None:
        return not exists
    return tag is None or not any(weak_compare(tag, candidate) for candidate in candidates)


def _coerce(value: ETag | str) -> ETag:
    return value if isinstance(value, ETag) else parse_etag(value)
