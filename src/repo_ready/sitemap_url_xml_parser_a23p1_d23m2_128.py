"""Parse standard XML sitemap ``urlset`` documents into typed entries.

Documents containing a DOCTYPE or entity declaration are rejected before
parsing, so no entities are ever defined or expanded.  Invalid input raises
:class:`SitemapParseError`.  Output order follows document order.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

SITEMAP_NS = "http://www.sitemaps.org/schemas/sitemap/0.9"
MAX_URLS = 50000

_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_LASTMOD_RE = re.compile(
    r"\d{4}(?:-\d{2}(?:-\d{2}"
    r"(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2}))?)?)?\Z"
)


class SitemapParseError(ValueError):
    """Raised when a sitemap document is malformed or unsafe."""


@dataclass(frozen=True)
class SitemapUrl:
    """One ``<url>`` entry."""

    loc: str
    lastmod: str | None = None
    priority: float | None = None


def _split(tag: str) -> tuple[str, str]:
    if tag.startswith("{"):
        ns, _, local = tag[1:].partition("}")
        return ns, local
    return "", tag


def _text(elem: ET.Element, name: str) -> str:
    if len(elem) > 0:
        raise SitemapParseError(f"<{name}> must not contain child elements")
    return (elem.text or "").strip()


def _parse_priority(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise SitemapParseError(f"invalid priority: {raw!r}") from None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise SitemapParseError(f"priority out of range 0.0-1.0: {raw!r}")
    return value


def _parse_url(elem: ET.Element) -> SitemapUrl:
    found: dict[str, str] = {}
    for child in elem:
        ns, local = _split(child.tag)
        if ns != SITEMAP_NS or local not in ("loc", "lastmod", "priority"):
            continue  # changefreq and extension elements are ignored
        if local in found:
            raise SitemapParseError(f"duplicate <{local}> in <url>")
        found[local] = _text(child, local)
    loc = found.get("loc")
    if not loc:
        raise SitemapParseError("<url> is missing a non-empty <loc>")
    if len(loc) > 2048:
        raise SitemapParseError("<loc> exceeds 2048 characters")
    if not re.match(r"[A-Za-z][A-Za-z0-9+.-]*://\S+\Z", loc):
        raise SitemapParseError(f"invalid loc: {loc!r}")
    lastmod = found.get("lastmod")
    if lastmod is not None and not _LASTMOD_RE.match(lastmod):
        raise SitemapParseError(f"invalid lastmod: {lastmod!r}")
    priority = None
    if "priority" in found:
        priority = _parse_priority(found["priority"])
    return SitemapUrl(loc=loc, lastmod=lastmod, priority=priority)


def parse_sitemap(document: str | bytes) -> tuple[SitemapUrl, ...]:
    """Parse a sitemap ``urlset`` document and return its URL entries."""
    if not isinstance(document, (str, bytes)):
        raise SitemapParseError("document must be str or bytes")
    probe = (
        document.decode("utf-8", errors="replace")
        if isinstance(document, bytes)
        else document
    )
    if not probe.strip():
        raise SitemapParseError("document is empty")
    if _FORBIDDEN_RE.search(probe):
        raise SitemapParseError("DOCTYPE and entity declarations are not allowed")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise SitemapParseError(f"malformed XML: {exc}") from None
    ns, local = _split(root.tag)
    if ns != SITEMAP_NS or local != "urlset":
        raise SitemapParseError("root element must be sitemap <urlset>")
    urls: list[SitemapUrl] = []
    for child in root:
        cns, clocal = _split(child.tag)
        if cns != SITEMAP_NS or clocal != "url":
            continue
        urls.append(_parse_url(child))
        if len(urls) > MAX_URLS:
            raise SitemapParseError(f"more than {MAX_URLS} URLs")
    return tuple(urls)
