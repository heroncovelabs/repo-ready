"""Parse RFC 8288 HTTP ``Link`` headers into typed relation records.

:func:`parse_link_header` turns a header value such as
``<https://api.example/items?page=2>; rel="next", <...>; rel="last"`` into a
tuple of :class:`LinkRelation` records, one per link-value, in header order.
Each record keeps the target URI, the relation types from its ``rel``
parameter (lower-cased, as relation types compare case-insensitively) and the
remaining parameters.

:func:`parse_pagination_links` extracts the ``next``, ``prev`` and ``last``
targets used for pagination into a :class:`PaginationLinks` record.  When a
relation occurs more than once, the first occurrence in the header wins.

Grammar handling follows RFC 8288 and the RFC 7230 list rule: empty list
elements (for example ``a, , b``) are ignored, a link-value without a ``rel``
parameter is parsed but carries no relation types, and valueless parameters
are accepted.  Malformed input raises :class:`ValueError` with the character
position of the problem; the message never echoes header content.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

NEXT = "next"
PREV = "prev"
LAST = "last"
PAGINATION_RELATIONS = (NEXT, PREV, LAST)

_TCHAR = frozenset("!#$%&'*+-.^_`|~" + string.ascii_letters + string.digits)
_OWS = frozenset(" \t")


@dataclass(frozen=True)
class LinkRelation:
    """One parsed link-value of a ``Link`` header.

    ``target`` is the URI-Reference between the angle brackets.  ``rels`` holds
    the lower-cased relation types from the ``rel`` parameter, empty when the
    link has no ``rel``.  ``params`` holds every other parameter as
    ``(lower-cased name, value)`` pairs in header order; valueless parameters
    have an empty value.
    """

    target: str
    rels: tuple[str, ...]
    params: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PaginationLinks:
    """The pagination targets found in a ``Link`` header; ``None`` if absent."""

    next_url: str | None = None
    prev_url: str | None = None
    last_url: str | None = None


class _Scanner:
    """A cursor over a header value with RFC 7230 token and string helpers."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def at_end(self) -> bool:
        return self.pos >= len(self.text)

    def peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def skip_ws(self) -> None:
        while not self.at_end() and self.text[self.pos] in _OWS:
            self.pos += 1

    def error(self, message: str) -> ValueError:
        return ValueError(f"malformed Link header at position {self.pos}: {message}")

    def token(self) -> str:
        start = self.pos
        while not self.at_end() and self.text[self.pos] in _TCHAR:
            self.pos += 1
        if self.pos == start:
            raise self.error("expected a token")
        return self.text[start : self.pos]

    def quoted_string(self) -> str:
        self.pos += 1  # opening quote, checked by the caller
        chars: list[str] = []
        while True:
            if self.at_end():
                raise self.error("unterminated quoted string")
            ch = self.text[self.pos]
            self.pos += 1
            if ch == '"':
                return "".join(chars)
            if ch == "\\":
                if self.at_end():
                    raise self.error("unterminated quoted pair")
                ch = self.text[self.pos]
                self.pos += 1
            if ch != "\t" and (ord(ch) < 0x20 or ord(ch) == 0x7F):
                raise self.error("control character in quoted string")
            chars.append(ch)

    def target(self) -> str:
        if self.peek() != "<":
            raise self.error("expected '<' to start a link target")
        end = self.text.find(">", self.pos + 1)
        if end == -1:
            raise self.error("unterminated link target")
        target = self.text[self.pos + 1 : end]
        if not target:
            raise self.error("empty link target")
        for ch in target:
            if ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F:
                raise self.error("whitespace or control character in link target")
        self.pos = end + 1
        return target


def _parse_link_value(scanner: _Scanner) -> LinkRelation:
    """Parse one ``<target> *( ";" link-param )`` element."""
    target = scanner.target()
    rels: tuple[str, ...] | None = None
    params: list[tuple[str, str]] = []
    while True:
        scanner.skip_ws()
        if scanner.peek() != ";":
            break
        scanner.pos += 1
        scanner.skip_ws()
        name = scanner.token().lower()
        scanner.skip_ws()
        value = ""
        if scanner.peek() == "=":
            scanner.pos += 1
            scanner.skip_ws()
            if scanner.peek() == '"':
                value = scanner.quoted_string()
            else:
                value = scanner.token()
        if name == "rel":
            if rels is not None:
                raise scanner.error("duplicate rel parameter")
            rels = tuple(value.lower().split())
        else:
            params.append((name, value))
    return LinkRelation(target=target, rels=rels or (), params=tuple(params))


def parse_link_header(header: str) -> tuple[LinkRelation, ...]:
    """Parse an RFC 8288 ``Link`` header value into :class:`LinkRelation` records.

    Records are returned in header order.  Empty or whitespace-only input
    yields an empty tuple, and empty list elements between commas are
    skipped.

    Raises:
        TypeError: if ``header`` is not a string.
        ValueError: if the header is malformed: a link target is missing,
            unterminated, empty or contains whitespace or control characters,
            a parameter name is missing, a quoted string is unterminated, a
            ``rel`` parameter is repeated, or link-values are not separated
            by commas.
    """
    if not isinstance(header, str):
        raise TypeError("header must be a str")
    scanner = _Scanner(header)
    links: list[LinkRelation] = []
    while True:
        scanner.skip_ws()
        if scanner.at_end():
            break
        if scanner.peek() == ",":  # empty list element
            scanner.pos += 1
            continue
        links.append(_parse_link_value(scanner))
        scanner.skip_ws()
        if scanner.at_end():
            break
        if scanner.peek() != ",":
            raise scanner.error("expected ',' between link values")
        scanner.pos += 1
    return tuple(links)


def parse_pagination_links(header: str) -> PaginationLinks:
    """Extract the ``next``, ``prev`` and ``last`` targets from a ``Link`` header.

    A link whose ``rel`` lists several types counts for each pagination type
    it names.  When a pagination relation appears more than once, the first
    occurrence wins.  Missing relations are ``None``.  Empty input yields
    ``PaginationLinks()``.

    Raises:
        TypeError: if ``header`` is not a string.
        ValueError: if the header is malformed (see :func:`parse_link_header`).
    """
    found: dict[str, str] = {}
    for link in parse_link_header(header):
        for rel in link.rels:
            if rel in PAGINATION_RELATIONS and rel not in found:
                found[rel] = link.target
    return PaginationLinks(
        next_url=found.get(NEXT),
        prev_url=found.get(PREV),
        last_url=found.get(LAST),
    )
