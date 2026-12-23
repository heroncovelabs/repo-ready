"""Parse standard XML sitemap ``urlset`` documents into deterministic entries.

Extracts ``loc``, ``lastmod`` and ``priority`` from each ``<url>``.  Parsing
uses :mod:`xml.etree.ElementTree`; documents containing a ``<!DOCTYPE`` or
``<!ENTITY`` declaration are rejected so no entities are ever expanded.
Invalid input raises :class:`SitemapParseError`.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime

SITEMAP_NS = "http://www.sitemaps.org/schemas/sitemap/0.9"
MAX_URLS = 50000

_DOCTYPE_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_ALLOWED_CHILDREN = frozenset({"loc", "lastmod", "changefreq", "priority"})


class SitemapParseError(ValueError):
    """Raised when a sitemap document is malformed or invalid."""


@dataclass(frozen=True)
class SitemapUrl:
    loc: str
    lastmod: str | None = None
    priority: float | None = None


def _local(tag: object) -> str:
    if not isinstance(tag, str):
        raise SitemapParseError("unexpected non-element node")
    if tag.startswith("{"):
        ns, _, name = tag[1:].partition("}")
        if ns != SITEMAP_NS:
            raise SitemapParseError(f"unexpected namespace: {ns}")
        return name
    return tag


def _validate_lastmod(value: str) -> str:
    try:
        if len(value) == 10:
            date.fromisoformat(value)
        else:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise SitemapParseError(f"invalid lastmod: {value!r}") from None
    return value


def _parse_priority(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise SitemapParseError(f"invalid priority: {value!r}") from None
    if not 0.0 <= number <= 1.0:  # also rejects NaN
        raise SitemapParseError(f"priority out of range: {value!r}")
    return number


def parse_sitemap(xml_text: str | bytes) -> list[SitemapUrl]:
    """Parse a sitemap ``urlset`` document; entries keep document order."""
    if isinstance(xml_text, bytes):
        raw = xml_text
        probe = xml_text.decode("utf-8", errors="ignore")
    elif isinstance(xml_text, str):
        raw = xml_text.encode("utf-8")
        probe = xml_text
    else:
        raise SitemapParseError("sitemap must be str or bytes")
    if not probe.strip():
        raise SitemapParseError("empty sitemap document")
    if _DOCTYPE_RE.search(probe):
        raise SitemapParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise SitemapParseError(f"malformed XML: {exc}") from None
    if _local(root.tag) != "urlset":
        raise SitemapParseError("root element must be urlset")

    entries: list[SitemapUrl] = []
    for url in root:
        if _local(url.tag) != "url":
            raise SitemapParseError(f"unexpected element in urlset: {_local(url.tag)}")
        fields: dict[str, str] = {}
        for child in url:
            name = _local(child.tag)
            if name not in _ALLOWED_CHILDREN:
                raise SitemapParseError(f"unexpected element in url: {name}")
            if name in fields:
                raise SitemapParseError(f"duplicate {name} element")
            fields[name] = (child.text or "").strip()
        loc = fields.get("loc", "")
        if not loc:
            raise SitemapParseError("url entry is missing loc")
        lastmod = fields.get("lastmod")
        if "lastmod" in fields:
            lastmod = _validate_lastmod(fields["lastmod"])
        priority = _parse_priority(fields["priority"]) if "priority" in fields else None
        entries.append(SitemapUrl(loc=loc, lastmod=lastmod, priority=priority))
        if len(entries) > MAX_URLS:
            raise SitemapParseError(f"more than {MAX_URLS} urls")
    return entries
