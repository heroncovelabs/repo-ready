"""Parse RFC 8288 ``Link`` headers into typed pagination relation records.

``parse_link_header(header)`` turns a ``Link`` header field value into one
:class:`LinkRelation` per relation type, in header order.  A link-value with
``rel="next last"`` yields two records sharing the same target.
``parse_pagination_links(header)`` keeps only the ``next``, ``prev`` and
``last`` relations and returns them as a :class:`PaginationLinks` record.

Grammar (RFC 8288 section 3)::

    Link       = #link-value
    link-value = "<" URI-Reference ">" *( OWS ";" OWS link-param )
    link-param = token BWS [ "=" BWS ( token / quoted-string ) ]

Rules applied:

* Empty list elements (``"<a>; rel=next, , <b>; rel=last"``) are skipped.
* Parameter names are case-insensitive and stored lowercase; parameters with
  no value are stored with an empty string value.  Quoted-string escapes are
  unescaped.
* ``rel`` is required; only its first occurrence counts.  Registered relation
  types are case-insensitive and stored lowercase; extension relation types
  (URIs, containing ``":"``) are kept verbatim.  ``previous`` is an alias of
  ``prev`` for pagination.
* Malformed input raises :class:`LinkHeaderError` (a ``ValueError``) with the
  offending position; a non-string header raises ``TypeError``.

Output depends only on the input string.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "LinkHeaderError",
    "LinkRelation",
    "PaginationLinks",
    "parse_link_header",
    "parse_pagination_links",
]

_TCHARS = frozenset("!#$%&'*+-.^_`|~0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_OWS = " \t"
_PAGINATION_ALIASES = {"next": "next", "prev": "prev", "previous": "prev", "last": "last"}


class LinkHeaderError(ValueError):
    """Raised when a ``Link`` header value is malformed."""


@dataclass(frozen=True, slots=True)
class LinkRelation:
    """One relation type of a link-value, with its target and other parameters."""

    rel: str
    target: str
    params: tuple[tuple[str, str], ...] = ()

    def param(self, name: str) -> str | None:
        """Return the first value of parameter ``name`` (case-insensitive), or ``None``."""
        wanted = name.lower()
        for key, value in self.params:
            if key == wanted:
                return value
        return None


@dataclass(frozen=True, slots=True)
class PaginationLinks:
    """The pagination relations found in a ``Link`` header; missing ones are ``None``."""

    next: LinkRelation | None = None
    prev: LinkRelation | None = None
    last: LinkRelation | None = None


class _Scanner:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def at_end(self) -> bool:
        return self.pos >= len(self.text)

    def peek(self) -> str:
        return "" if self.at_end() else self.text[self.pos]

    def skip_ows(self) -> None:
        while not self.at_end() and self.text[self.pos] in _OWS:
            self.pos += 1

    def error(self, message: str) -> LinkHeaderError:
        return LinkHeaderError(f"{message} at position {self.pos}")

    def expect(self, char: str) -> None:
        if self.peek() != char:
            found = repr(self.peek()) if not self.at_end() else "end of input"
            raise self.error(f"expected {char!r}, found {found}")
        self.pos += 1

    def token(self, what: str) -> str:
        start = self.pos
        while not self.at_end() and self.text[self.pos] in _TCHARS:
            self.pos += 1
        if self.pos == start:
            raise self.error(f"expected {what}")
        return self.text[start : self.pos]

    def quoted_string(self) -> str:
        self.expect('"')
        chars: list[str] = []
        while True:
            if self.at_end():
                raise self.error("unterminated quoted-string")
            char = self.text[self.pos]
            self.pos += 1
            if char == '"':
                return "".join(chars)
            if char == "\\":
                if self.at_end():
                    raise self.error("unterminated quoted-string")
                char = self.text[self.pos]
                self.pos += 1
            if _is_control(char):
                raise self.error("control character in quoted-string")
            chars.append(char)

    def target(self) -> str:
        self.expect("<")
        end = self.text.find(">", self.pos)
        if end < 0:
            raise self.error("unterminated URI reference")
        uri = self.text[self.pos : end]
        if not uri:
            raise self.error("empty URI reference")
        if any(char.isspace() or char == "<" or _is_control(char) for char in uri):
            raise self.error(f"invalid character in URI reference {uri!r}")
        self.pos = end + 1
        return uri


def _is_control(char: str) -> bool:
    return (ord(char) < 0x20 and char != "\t") or ord(char) == 0x7F


def _normalise_rel(rel: str) -> str:
    return rel if ":" in rel else rel.lower()


def _parse_link_value(scanner: _Scanner) -> list[LinkRelation]:
    start = scanner.pos
    target = scanner.target()
    params: list[tuple[str, str]] = []
    rel_value: str | None = None
    while True:
        scanner.skip_ows()
        if scanner.peek() != ";":
            break
        scanner.pos += 1
        scanner.skip_ows()
        name = scanner.token("parameter name").lower()
        scanner.skip_ows()
        value = ""
        if scanner.peek() == "=":
            scanner.pos += 1
            scanner.skip_ows()
            value = scanner.quoted_string() if scanner.peek() == '"' else scanner.token("parameter value")
        if name != "rel":
            params.append((name, value))
        elif rel_value is None:
            rel_value = value
    if rel_value is None:
        raise LinkHeaderError(f"link-value at position {start} has no rel parameter")
    rels = rel_value.split()
    if not rels:
        raise LinkHeaderError(f"link-value at position {start} has an empty rel parameter")
    frozen_params = tuple(params)
    return [LinkRelation(_normalise_rel(rel), target, frozen_params) for rel in rels]


def parse_link_header(header: str) -> tuple[LinkRelation, ...]:
    """Parse a ``Link`` header value into relation records in header order.

    A blank header yields an empty tuple.  Raises :class:`LinkHeaderError` for
    malformed input and ``TypeError`` when ``header`` is not a string.
    """
    if not isinstance(header, str):
        raise TypeError(f"Link header must be a str, not {type(header).__name__}")
    scanner = _Scanner(header)
    records: list[LinkRelation] = []
    while True:
        scanner.skip_ows()
        if scanner.at_end():
            break
        if scanner.peek() == ",":
            scanner.pos += 1
            continue
        records.extend(_parse_link_value(scanner))
        scanner.skip_ows()
        if not scanner.at_end():
            scanner.expect(",")
    return tuple(records)


def parse_pagination_links(header: str) -> PaginationLinks:
    """Extract the ``next``, ``prev`` and ``last`` relations from a ``Link`` header.

    Other relation types are ignored.  A relation repeated with the same target
    keeps its first record; repeated with a different target it raises
    :class:`LinkHeaderError` because the pagination would be ambiguous.
    """
    found: dict[str, LinkRelation] = {}
    for record in parse_link_header(header):
        field = _PAGINATION_ALIASES.get(record.rel)
        if field is None:
            continue
        previous = found.get(field)
        if previous is None:
            found[field] = record
        elif previous.target != record.target:
            raise LinkHeaderError(
                f"conflicting targets for rel={field!r}: {previous.target!r} and {record.target!r}"
            )
    return PaginationLinks(**found)
