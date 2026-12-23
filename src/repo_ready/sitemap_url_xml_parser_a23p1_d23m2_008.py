"""Parse standard XML sitemap ``<urlset>`` documents into typed entries.

Each ``<url>`` element yields a :class:`SitemapUrl` carrying its ``loc``,
optional ``lastmod`` and optional ``priority``, in document order.  Other
children (``changefreq``, extension elements such as ``image:image``) are
ignored.

Documents are parsed with :mod:`xml.etree.ElementTree`.  Any ``<!DOCTYPE>``
or ``<!ENTITY>`` declaration is rejected before parsing, so no internal or
external entities are ever defined or expanded (the same protection
``defusedxml`` provides, without the extra dependency).  Every malformed or
out-of-spec value raises :class:`SitemapError`.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlsplit

SITEMAP_NAMESPACE = "http://www.sitemaps.org/schemas/sitemap/0.9"
MAX_URLS = 50_000

_URLSET_TAG = f"{{{SITEMAP_NAMESPACE}}}urlset"
_URL_TAG = f"{{{SITEMAP_NAMESPACE}}}url"
_LOC_TAG = f"{{{SITEMAP_NAMESPACE}}}loc"
_LASTMOD_TAG = f"{{{SITEMAP_NAMESPACE}}}lastmod"
_PRIORITY_TAG = f"{{{SITEMAP_NAMESPACE}}}priority"

_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
# W3C Datetime profile of ISO 8601, as required by the sitemap protocol.
_W3C_DATETIME_RE = re.compile(
    r"(?P<year>\d{4})"
    r"(?:-(?P<month>\d{2})"
    r"(?:-(?P<day>\d{2})"
    r"(?:T(?P<hour>\d{2}):(?P<minute>\d{2})"
    r"(?::(?P<second>\d{2})(?:\.\d+)?)?"
    r"(?P<tz>Z|[+-]\d{2}:\d{2}))?)?)?"
)
_PRIORITY_RE = re.compile(r"\d+(?:\.\d*)?|\.\d+")


class SitemapError(ValueError):
    """Raised when a sitemap document is unsafe, malformed or out of spec."""


@dataclass(frozen=True)
class SitemapUrl:
    """One ``<url>`` entry of a sitemap."""

    loc: str
    lastmod: str | None = None
    priority: float | None = None


def parse_sitemap(
    document: str | bytes, *, max_urls: int = MAX_URLS
) -> tuple[SitemapUrl, ...]:
    """Parse a sitemap ``<urlset>`` document into entries in document order.

    ``document`` may be text or UTF-8 encoded bytes.  At most ``max_urls``
    entries are accepted (the protocol limit by default).
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError(
            f"document must be str or bytes, not {type(document).__name__}"
        )
    if isinstance(max_urls, bool) or not isinstance(max_urls, int):
        raise TypeError("max_urls must be an int")
    if max_urls < 1:
        raise ValueError("max_urls must be at least 1")

    text = _decode(document)
    if not text.strip():
        raise SitemapError("sitemap document is empty")
    if _DECLARATION_RE.search(text):
        raise SitemapError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise SitemapError(f"malformed XML: {exc}") from None

    if root.tag != _URLSET_TAG:
        raise SitemapError(
            f"root element must be <urlset> in namespace {SITEMAP_NAMESPACE}"
        )

    url_elements = root.findall(_URL_TAG)
    if len(url_elements) > max_urls:
        raise SitemapError(
            f"sitemap has {len(url_elements)} URLs, exceeding the limit "
            f"of {max_urls}"
        )
    return tuple(
        _parse_url(element, index)
        for index, element in enumerate(url_elements, start=1)
    )


def _decode(document: str | bytes) -> str:
    if isinstance(document, str):
        return document.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}")
    try:
        return document.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise SitemapError("sitemap bytes must be UTF-8 encoded") from None


def _parse_url(element: ET.Element, index: int) -> SitemapUrl:
    loc_text = _child_text(element, _LOC_TAG, "loc", index)
    if loc_text is None:
        raise SitemapError(f"url #{index}: missing <loc>")
    lastmod_text = _child_text(element, _LASTMOD_TAG, "lastmod", index)
    priority_text = _child_text(element, _PRIORITY_TAG, "priority", index)
    return SitemapUrl(
        loc=_validate_loc(loc_text, index),
        lastmod=(
            None
            if lastmod_text is None
            else _validate_lastmod(lastmod_text, index)
        ),
        priority=(
            None
            if priority_text is None
            else _parse_priority(priority_text, index)
        ),
    )


def _child_text(
    element: ET.Element, tag: str, name: str, index: int
) -> str | None:
    children = element.findall(tag)
    if not children:
        return None
    if len(children) > 1:
        raise SitemapError(f"url #{index}: duplicate <{name}>")
    value = (children[0].text or "").strip()
    if not value:
        raise SitemapError(f"url #{index}: empty <{name}>")
    return value


def _validate_loc(value: str, index: int) -> str:
    try:
        parts = urlsplit(value)
    except ValueError:
        raise SitemapError(f"url #{index}: invalid <loc> URL") from None
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise SitemapError(
            f"url #{index}: <loc> must be an absolute http(s) URL"
        )
    if any(char.isspace() for char in value):
        raise SitemapError(f"url #{index}: <loc> must not contain whitespace")
    return value


def _validate_lastmod(value: str, index: int) -> str:
    match = _W3C_DATETIME_RE.fullmatch(value)
    if match is None:
        raise SitemapError(
            f"url #{index}: <lastmod> is not a W3C datetime: {value!r}"
        )
    year = int(match["year"])
    month = int(match["month"] or 1)
    day = int(match["day"] or 1)
    try:
        date(year, month, day)
    except ValueError:
        raise SitemapError(
            f"url #{index}: <lastmod> is not a valid date: {value!r}"
        ) from None
    hour = int(match["hour"] or 0)
    minute = int(match["minute"] or 0)
    second = int(match["second"] or 0)
    if hour > 23 or minute > 59 or second > 59:
        raise SitemapError(
            f"url #{index}: <lastmod> is not a valid time: {value!r}"
        )
    tz = match["tz"]
    if tz and tz != "Z" and (int(tz[1:3]) > 23 or int(tz[4:6]) > 59):
        raise SitemapError(
            f"url #{index}: <lastmod> has an invalid offset: {value!r}"
        )
    return value


def _parse_priority(value: str, index: int) -> float:
    if not _PRIORITY_RE.fullmatch(value):
        raise SitemapError(
            f"url #{index}: <priority> is not a decimal number: {value!r}"
        )
    priority = float(value)
    if not math.isfinite(priority) or not 0.0 <= priority <= 1.0:
        raise SitemapError(
            f"url #{index}: <priority> must be between 0.0 and 1.0: {value!r}"
        )
    return priority
