"""Parse RFC 8288 HTTP ``Link`` headers into typed relation records.

:func:`parse_link_header` turns a raw header value into a tuple of
:class:`LinkRelation` records in header order.  :func:`parse_pagination_links`
builds on it and picks out the ``next``, ``prev`` and ``last`` relations
commonly used for API pagination.

Parsing follows the RFC 8288 grammar::

    Link       = #link-value
    link-value = "<" URI-Reference ">" *( OWS ";" OWS link-param )
    link-param = token BWS [ "=" BWS ( token / quoted-string ) ]

Empty list elements (``", ,"``) are skipped as allowed by RFC 9110.  Parameter
names are lower-cased and, as RFC 8288 section 3 requires, only the first
occurrence of each parameter is kept.  Registered relation types are compared
case-insensitively, so they are lower-cased; extension relation types (URIs)
are kept verbatim.  Malformed input raises :class:`LinkHeaderError` with the
offending position.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlsplit

_OWS = " \t"
_TOKEN_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_REG_REL_TYPE_RE = re.compile(r"[a-z][a-z0-9.\-]*", re.IGNORECASE)
# Whitespace, controls and the delimiters "<" and ">" never appear in a URI.
_INVALID_URI_CHAR_RE = re.compile(r"[\x00-\x20\x7f<>]")
_PAGINATION_RELS = {"next": "next", "prev": "prev", "previous": "prev", "last": "last"}


class LinkHeaderError(ValueError):
    """Raised when a ``Link`` header value is malformed."""


@dataclass(frozen=True)
class LinkRelation:
    """One ``link-value`` from a ``Link`` header.

    ``rels`` holds the space-separated relation types of the ``rel``
    parameter (empty when absent).  ``params`` holds every parameter as
    ``(name, value)`` pairs in header order; a parameter without a value has
    the value ``""``.
    """

    url: str
    rels: tuple[str, ...]
    params: tuple[tuple[str, str], ...]

    def param(self, name: str) -> str | None:
        """Return the value of parameter ``name`` (case-insensitive), if any."""
        wanted = name.lower()
        for key, value in self.params:
            if key == wanted:
                return value
        return None


@dataclass(frozen=True)
class PaginationLink:
    """A pagination relation with the ``page`` query parameter, if numeric."""

    rel: str
    url: str
    page: int | None


@dataclass(frozen=True)
class PaginationLinks:
    """The ``next``, ``prev`` and ``last`` links of a paginated response."""

    next: PaginationLink | None = None
    prev: PaginationLink | None = None
    last: PaginationLink | None = None


def parse_link_header(header: str) -> tuple[LinkRelation, ...]:
    """Parse a ``Link`` header value into relation records in header order."""
    if not isinstance(header, str):
        raise TypeError(f"header must be a str, not {type(header).__name__}")
    links: list[LinkRelation] = []
    pos = 0
    while True:
        pos = _skip_ows(header, pos)
        if pos >= len(header):
            break
        if header[pos] == ",":
            pos += 1
            continue
        link, pos = _parse_link_value(header, pos)
        links.append(link)
    return tuple(links)


def parse_pagination_links(header: str) -> PaginationLinks:
    """Extract the ``next``, ``prev`` and ``last`` links from a header value.

    ``previous`` is accepted as a synonym of ``prev``.  Other relation types
    are ignored.  A relation that points to two different URLs raises
    :class:`LinkHeaderError`; repeating the same URL is harmless.
    """
    found: dict[str, PaginationLink] = {}
    for link in parse_link_header(header):
        for rel in link.rels:
            name = _PAGINATION_RELS.get(rel)
            if name is None:
                continue
            existing = found.get(name)
            if existing is not None:
                if existing.url != link.url:
                    raise LinkHeaderError(f"conflicting URLs for rel {name!r}")
                continue
            found[name] = PaginationLink(
                rel=name, url=link.url, page=_page_number(link.url)
            )
    return PaginationLinks(
        next=found.get("next"), prev=found.get("prev"), last=found.get("last")
    )


def _skip_ows(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in _OWS:
        pos += 1
    return pos


def _parse_link_value(header: str, pos: int) -> tuple[LinkRelation, int]:
    if header[pos] != "<":
        raise LinkHeaderError(f"expected '<' at position {pos}")
    end = header.find(">", pos + 1)
    if end == -1:
        raise LinkHeaderError(f"unterminated URI reference at position {pos}")
    url = header[pos + 1 : end]
    invalid = _INVALID_URI_CHAR_RE.search(url)
    if invalid is not None:
        raise LinkHeaderError(
            f"invalid character in URI reference at position {pos + 1 + invalid.start()}"
        )
    pos = end + 1
    params: dict[str, str] = {}
    while True:
        pos = _skip_ows(header, pos)
        if pos >= len(header) or header[pos] == ",":
            break
        if header[pos] != ";":
            raise LinkHeaderError(f"expected ';' at position {pos}")
        name, value, pos = _parse_link_param(header, _skip_ows(header, pos + 1))
        params.setdefault(name, value)
    rels = tuple(_normalize_rel(rel) for rel in params.get("rel", "").split())
    return LinkRelation(url=url, rels=rels, params=tuple(params.items())), pos


def _parse_link_param(header: str, pos: int) -> tuple[str, str, int]:
    match = _TOKEN_RE.match(header, pos)
    if match is None:
        raise LinkHeaderError(f"expected parameter name at position {pos}")
    name = match.group().lower()
    pos = _skip_ows(header, match.end())
    if pos >= len(header) or header[pos] != "=":
        return name, "", pos
    pos = _skip_ows(header, pos + 1)
    if pos < len(header) and header[pos] == '"':
        value, pos = _parse_quoted_string(header, pos)
        return name, value, pos
    match = _TOKEN_RE.match(header, pos)
    if match is None:
        raise LinkHeaderError(f"expected value for parameter {name!r} at position {pos}")
    return name, match.group(), match.end()


def _parse_quoted_string(header: str, pos: int) -> tuple[str, int]:
    start = pos
    chars: list[str] = []
    pos += 1
    while pos < len(header):
        char = header[pos]
        if char == '"':
            return "".join(chars), pos + 1
        if char == "\\":
            pos += 1
            if pos >= len(header):
                break
            char = header[pos]
        chars.append(char)
        pos += 1
    raise LinkHeaderError(f"unterminated quoted string at position {start}")


def _normalize_rel(rel: str) -> str:
    return rel.lower() if _REG_REL_TYPE_RE.fullmatch(rel) else rel


def _page_number(url: str) -> int | None:
    for key, value in parse_qsl(urlsplit(url).query, keep_blank_values=True):
        if key == "page":
            return int(value) if value.isascii() and value.isdigit() else None
    return None
