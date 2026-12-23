"""Parse RFC 8288 HTTP ``Link`` headers into typed relation records.

Pure standard library. ``parse_link_header`` returns one ``LinkRelation`` per
(link, relation type) pair in header order. ``parse_pagination_links`` reduces
that to the ``next`` / ``prev`` / ``last`` pagination relations.

Parsing is fail-closed: empty headers or items, missing ``<...>``, malformed
parameters, unterminated quoted strings, valueless or duplicate ``rel``
parameters and non-string input raise ``LinkHeaderError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = [
    "LinkHeaderError",
    "LinkRelation",
    "PaginationLinks",
    "PAGINATION_RELS",
    "parse_link_header",
    "parse_pagination_links",
]

PAGINATION_RELS: tuple[str, ...] = ("next", "prev", "last")

_TOKEN_CHARS = frozenset(
    "!#$%&'*+-.^_`|~0123456789"
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
)
_WS = " \t"


class LinkHeaderError(ValueError):
    """Raised when a Link header is malformed."""


@dataclass(frozen=True)
class LinkRelation:
    """One link target with one relation type (lower-cased)."""

    rel: str
    url: str
    params: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PaginationLinks:
    """Pagination targets; ``None`` when the relation is absent."""

    next: Optional[LinkRelation] = None
    prev: Optional[LinkRelation] = None
    last: Optional[LinkRelation] = None


class _Scanner:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def skip_ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] in _WS:
            self.pos += 1

    def peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def done(self) -> bool:
        return self.pos >= len(self.text)

    def token(self) -> str:
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] in _TOKEN_CHARS:
            self.pos += 1
        if start == self.pos:
            raise LinkHeaderError(f"expected token at position {start}")
        return self.text[start : self.pos]

    def quoted(self) -> str:
        self.pos += 1  # opening quote
        out: list[str] = []
        while self.pos < len(self.text):
            ch = self.text[self.pos]
            self.pos += 1
            if ch == "\\":
                if self.pos >= len(self.text):
                    break
                out.append(self.text[self.pos])
                self.pos += 1
            elif ch == '"':
                return "".join(out)
            else:
                out.append(ch)
        raise LinkHeaderError("unterminated quoted string")


def _parse_one(sc: _Scanner) -> list[LinkRelation]:
    sc.skip_ws()
    if sc.peek() != "<":
        raise LinkHeaderError(f"expected '<' at position {sc.pos}")
    end = sc.text.find(">", sc.pos + 1)
    if end == -1:
        raise LinkHeaderError("unterminated link target")
    url = sc.text[sc.pos + 1 : end]
    if not url.strip() or any(c in url for c in " \t\r\n<"):
        raise LinkHeaderError(f"invalid link target: {url!r}")
    sc.pos = end + 1
    params: list[tuple[str, str]] = []
    rel_value: Optional[str] = None
    while True:
        sc.skip_ws()
        if sc.peek() != ";":
            break
        sc.pos += 1
        sc.skip_ws()
        name = sc.token().lower()
        sc.skip_ws()
        if sc.peek() != "=":
            raise LinkHeaderError(f"parameter {name!r} has no value")
        sc.pos += 1
        sc.skip_ws()
        if sc.peek() == '"':
            value = sc.quoted()
        else:
            value = sc.token()
        if name == "rel":
            if rel_value is not None:
                raise LinkHeaderError("duplicate rel parameter")
            rel_value = value
        else:
            params.append((name, value))
    if rel_value is None:
        raise LinkHeaderError(f"link {url!r} has no rel parameter")
    rels: list[str] = []
    for r in rel_value.split():
        r = r.lower()
        if r not in rels:
            rels.append(r)
    if not rels:
        raise LinkHeaderError("empty rel parameter")
    frozen = tuple(params)
    return [LinkRelation(rel=r, url=url, params=frozen) for r in rels]


def parse_link_header(header: str) -> tuple[LinkRelation, ...]:
    """Parse a Link header value into relation records, in header order."""
    if not isinstance(header, str):
        raise LinkHeaderError("Link header must be a string")
    if not header.strip():
        raise LinkHeaderError("Link header is empty")
    sc = _Scanner(header)
    result: list[LinkRelation] = []
    while True:
        result.extend(_parse_one(sc))
        sc.skip_ws()
        if sc.done():
            break
        if sc.peek() != ",":
            raise LinkHeaderError(f"unexpected character at position {sc.pos}")
        sc.pos += 1
    return tuple(result)


def parse_pagination_links(header: Optional[str]) -> PaginationLinks:
    """Return next/prev/last links; ``None`` or blank header gives no links.

    The first link carrying a given pagination relation wins.
    """
    if header is None or (isinstance(header, str) and not header.strip()):
        return PaginationLinks()
    found: dict[str, LinkRelation] = {}
    for rec in parse_link_header(header):
        if rec.rel in PAGINATION_RELS and rec.rel not in found:
            found[rec.rel] = rec
    return PaginationLinks(
        next=found.get("next"), prev=found.get("prev"), last=found.get("last")
    )
