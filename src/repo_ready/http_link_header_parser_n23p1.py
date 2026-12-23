"""Parse RFC 8288 HTTP ``Link`` headers into typed relation records.

:func:`parse_link_header` turns a raw ``Link`` header value into a tuple of
:class:`LinkRelation` records, one per relation type.  A link-value whose
``rel`` parameter names several space-separated relation types (for example
``rel="next last"``) yields one record per type, in header order.

:func:`parse_pagination_links` picks the ``next``, ``prev`` and ``last``
relations out of such a header for paginated HTTP APIs, as a
:class:`PaginationLinks` record.  ``previous`` is accepted as a synonym of
``prev``, as RFC 8288 registers both names.

Parsing is deterministic and pure: the same input always yields equal output
and nothing is resolved, fetched or logged.  Malformed input raises
:class:`LinkHeaderError`; it is never silently skipped.  Relation types and
parameter names are case-insensitive and are returned lower-cased.  Target
URIs are returned exactly as written.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

__all__ = [
    "LinkHeaderError",
    "LinkRelation",
    "PaginationLinks",
    "parse_link_header",
    "parse_pagination_links",
]

_TOKEN_CHARS = frozenset(
    string.ascii_letters + string.digits + "!#$%&'*+-.^_`|~"
)
_OWS = " \t"
_PAGINATION_RELS = ("next", "prev", "last")
_PREV_ALIASES = frozenset({"prev", "previous"})


class LinkHeaderError(ValueError):
    """Raised when a ``Link`` header value is malformed or ambiguous."""


@dataclass(frozen=True)
class LinkRelation:
    """One relation type linked to one target URI.

    ``rel`` is the lower-cased relation type.  ``uri`` is the target exactly as
    written between the angle brackets.  ``params`` holds the remaining link
    parameters in header order as ``(lower-cased name, value)`` pairs; a
    parameter given without ``=`` has a value of ``""``.
    """

    rel: str
    uri: str
    params: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PaginationLinks:
    """The ``next``, ``prev`` and ``last`` targets of a paginated response.

    A field is ``None`` when the header carries no such relation.
    """

    next_uri: str | None = None
    prev_uri: str | None = None
    last_uri: str | None = None


def parse_link_header(value: str) -> tuple[LinkRelation, ...]:
    """Parse a ``Link`` header value into relation records.

    An empty or whitespace-only value yields an empty tuple.  Empty list
    elements (stray commas) are ignored, as RFC 7230 list syntax allows them.

    Raises:
        LinkHeaderError: if ``value`` is not a string, or any link-value is
            malformed, has no ``rel`` parameter, or has an empty ``rel``.
    """
    if not isinstance(value, str):
        raise LinkHeaderError(
            f"Link header must be a string, not {type(value).__name__}"
        )

    relations: list[LinkRelation] = []
    length = len(value)
    pos = 0
    while True:
        pos = _skip_ows(value, pos)
        if pos >= length:
            break
        if value[pos] == ",":
            pos += 1
            continue

        uri, pos = _read_target(value, pos)
        params: list[tuple[str, str]] = []
        while True:
            pos = _skip_ows(value, pos)
            if pos >= length or value[pos] == ",":
                break
            if value[pos] != ";":
                raise LinkHeaderError(
                    f"expected ';' or ',' at offset {pos}, found {value[pos]!r}"
                )
            pos = _skip_ows(value, pos + 1)
            name, pos = _read_token(value, pos, "parameter name")
            pos = _skip_ows(value, pos)
            param_value = ""
            if pos < length and value[pos] == "=":
                pos = _skip_ows(value, pos + 1)
                if pos < length and value[pos] == '"':
                    param_value, pos = _read_quoted_string(value, pos)
                else:
                    param_value, pos = _read_token(value, pos, "parameter value")
            params.append((name.lower(), param_value))

        if pos < length:
            pos += 1  # consume the ',' separating link-values
        relations.extend(_build_relations(uri, params))

    return tuple(relations)


def parse_pagination_links(value: str) -> PaginationLinks:
    """Extract the ``next``, ``prev`` and ``last`` targets from a ``Link`` header.

    ``previous`` counts as ``prev``.  Repeating a relation with the same target
    is allowed; repeating it with different targets is ambiguous.

    Raises:
        LinkHeaderError: if the header is malformed (see
            :func:`parse_link_header`) or names two different targets for the
            same pagination relation.
    """
    targets: dict[str, str] = {}
    for relation in parse_link_header(value):
        if relation.rel in _PREV_ALIASES:
            key = "prev"
        elif relation.rel in _PAGINATION_RELS:
            key = relation.rel
        else:
            continue
        existing = targets.get(key)
        if existing is not None and existing != relation.uri:
            raise LinkHeaderError(
                f"ambiguous {key!r} relation: {existing!r} and {relation.uri!r}"
            )
        targets[key] = relation.uri

    return PaginationLinks(
        next_uri=targets.get("next"),
        prev_uri=targets.get("prev"),
        last_uri=targets.get("last"),
    )


def _build_relations(
    uri: str, params: list[tuple[str, str]]
) -> list[LinkRelation]:
    rel_values = [param_value for name, param_value in params if name == "rel"]
    if not rel_values:
        raise LinkHeaderError(f"link to {uri!r} has no 'rel' parameter")
    if len(rel_values) > 1:
        raise LinkHeaderError(f"link to {uri!r} has more than one 'rel' parameter")

    rel_types = rel_values[0].split()
    if not rel_types:
        raise LinkHeaderError(f"link to {uri!r} has an empty 'rel' parameter")

    other_params = tuple(
        (name, param_value) for name, param_value in params if name != "rel"
    )
    return [
        LinkRelation(rel=rel_type.lower(), uri=uri, params=other_params)
        for rel_type in rel_types
    ]


def _skip_ows(value: str, pos: int) -> int:
    while pos < len(value) and value[pos] in _OWS:
        pos += 1
    return pos


def _read_target(value: str, pos: int) -> tuple[str, int]:
    if value[pos] != "<":
        raise LinkHeaderError(
            f"expected '<' starting a link target at offset {pos}, "
            f"found {value[pos]!r}"
        )
    end = value.find(">", pos + 1)
    if end == -1:
        raise LinkHeaderError(f"unterminated link target starting at offset {pos}")
    uri = value[pos + 1 : end]
    if not uri:
        raise LinkHeaderError(f"empty link target at offset {pos}")
    for char in uri:
        if char.isspace() or ord(char) < 0x20 or ord(char) == 0x7F:
            raise LinkHeaderError(
                f"link target {uri!r} contains whitespace or control characters"
            )
    return uri, end + 1


def _read_token(value: str, pos: int, what: str) -> tuple[str, int]:
    start = pos
    while pos < len(value) and value[pos] in _TOKEN_CHARS:
        pos += 1
    if pos == start:
        found = value[pos] if pos < len(value) else "end of header"
        raise LinkHeaderError(
            f"expected a {what} at offset {pos}, found {found!r}"
        )
    return value[start:pos], pos


def _read_quoted_string(value: str, pos: int) -> tuple[str, int]:
    start = pos
    pos += 1  # opening quote
    chars: list[str] = []
    while pos < len(value):
        char = value[pos]
        if char == '"':
            return "".join(chars), pos + 1
        if char == "\\":
            pos += 1
            if pos >= len(value):
                break
            char = value[pos]
        if (ord(char) < 0x20 and char != "\t") or ord(char) == 0x7F:
            raise LinkHeaderError(
                f"control character in quoted string at offset {pos}"
            )
        chars.append(char)
        pos += 1
    raise LinkHeaderError(f"unterminated quoted string starting at offset {start}")
