"""Parse and compare HTTP entity tags and evaluate ``If-None-Match``.

Pure standard library, following RFC 9110 sections 8.8.3 and 13.1.2.

An entity tag is ``"opaque"`` (strong) or ``W/"opaque"`` (weak).  The ``W/``
prefix is case-sensitive.  The opaque part may be empty and may hold any
visible ASCII character except ``"``, or any character from U+0080 to U+00FF
(``obs-text``).  A backslash is an ordinary character, not an escape.  Spaces
and tabs around a tag are ignored; anything else raises :class:`ValueError`,
and a value of the wrong type raises :class:`TypeError`.

:func:`strong_compare` matches two tags only when neither is weak and their
opaque parts are identical.  :func:`weak_compare` ignores weakness.

:func:`evaluate_if_none_match` returns whether the precondition holds, using
weak comparison.  When it returns ``False`` a server answers ``304`` to GET
and HEAD requests and ``412`` to other methods.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_OPAQUE = r"[\x21\x23-\x7e\x80-\xff]*"
_ENTITY_TAG = re.compile(rf'(W/)?"({_OPAQUE})"')
_OWS = " \t"


@dataclass(frozen=True)
class ETag:
    """An entity tag: its unquoted opaque part and whether it is weak.

    ``==`` compares both fields; use :func:`strong_compare` or
    :func:`weak_compare` for HTTP semantics.  ``str()`` gives the header form.
    """

    opaque: str
    weak: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.opaque, str):
            raise TypeError("opaque must be a string")
        if not isinstance(self.weak, bool):
            raise TypeError("weak must be a bool")
        if re.fullmatch(_OPAQUE, self.opaque) is None:
            raise ValueError(f"invalid opaque-tag characters: {self.opaque!r}")

    def __str__(self) -> str:
        prefix = "W/" if self.weak else ""
        return f'{prefix}"{self.opaque}"'


def _from_match(match: re.Match[str]) -> ETag:
    return ETag(match.group(2), match.group(1) is not None)


def parse_etag(value: str) -> ETag:
    """Parse a single entity tag, such as an ``ETag`` header value."""
    if not isinstance(value, str):
        raise TypeError("entity tag must be a string")
    match = _ENTITY_TAG.fullmatch(value.strip(_OWS))
    if match is None:
        raise ValueError(f"invalid entity tag: {value!r}")
    return _from_match(match)


def parse_etag_list(value: str) -> tuple[ETag, ...]:
    """Parse a comma-separated list of entity tags, keeping order.

    Commas inside quotes belong to the tag.  Empty list elements are skipped,
    so a blank value gives an empty tuple.  ``*`` is not an entity tag and is
    rejected here.  Join repeated header lines with commas before parsing.
    """
    if not isinstance(value, str):
        raise TypeError("entity tag list must be a string")
    tags: list[ETag] = []
    position = 0
    separated = True
    while position < len(value):
        char = value[position]
        if char == ",":
            separated = True
            position += 1
        elif char in _OWS:
            position += 1
        else:
            match = _ENTITY_TAG.match(value, position)
            if match is None or not separated:
                raise ValueError(f"invalid entity tag list: {value!r}")
            tags.append(_from_match(match))
            separated = False
            position = match.end()
    return tuple(tags)


def _coerce(value: ETag | str) -> ETag:
    return value if isinstance(value, ETag) else parse_etag(value)


def strong_compare(left: ETag | str, right: ETag | str) -> bool:
    """Return whether both tags are strong and have the same opaque part."""
    first, second = _coerce(left), _coerce(right)
    return not first.weak and not second.weak and first.opaque == second.opaque


def weak_compare(left: ETag | str, right: ETag | str) -> bool:
    """Return whether the opaque parts match, ignoring weakness."""
    return _coerce(left).opaque == _coerce(right).opaque


def evaluate_if_none_match(
    header: str | None,
    current: ETag | str | None,
    *,
    exists: bool | None = None,
) -> bool:
    """Return ``True`` if the ``If-None-Match`` precondition holds.

    ``header`` is the field value, or ``None`` when the request has none.
    ``current`` is the selected representation's entity tag, or ``None`` when
    there is no tag.  ``exists`` says whether a current representation exists
    and defaults to ``current is not None``; pass ``True`` for a representation
    without a tag, which only ``*`` can match.

    The result is ``False`` when ``header`` is ``*`` and a representation
    exists, or when a listed tag weakly matches ``current``.  A malformed
    header raises :class:`ValueError`, as does a ``current`` tag combined with
    ``exists=False``.
    """
    tag = None if current is None else _coerce(current)
    if exists is None:
        exists = tag is not None
    elif not exists and tag is not None:
        raise ValueError("a missing representation cannot have an entity tag")

    if header is None:
        return True
    if not isinstance(header, str):
        raise TypeError("If-None-Match must be a string or None")
    if header.strip(_OWS) == "*":
        return not exists

    candidates = parse_etag_list(header)
    if tag is None:
        return True
    return not any(weak_compare(candidate, tag) for candidate in candidates)
