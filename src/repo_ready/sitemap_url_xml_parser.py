"""Parse XML sitemap ``<urlset>`` documents into deterministic URL records.

Each ``<url>`` entry of a standard sitemap (https://www.sitemaps.org/protocol.html)
yields a :class:`SitemapUrl` carrying its ``<loc>``, optional ``<lastmod>`` and
optional ``<priority>``.  Unrecognised child elements are ignored.

The document is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying a
``<!DOCTYPE>`` declaration are rejected before parsing, so no internal or
external entities are ever defined or expanded.  Input is validated strictly:
a ``<url>`` without exactly one non-empty ``<loc>``, an absolute URL that is not
HTTP(S), a malformed ``<lastmod>`` or an out-of-range ``<priority>`` raises
:class:`SitemapParseError` rather than being silently dropped.

Results are returned in document order and never contain timestamps, random
identifiers or host paths, so the same input always produces the same output.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

SITEMAP_NAMESPACE = "http://www.sitemaps.org/schemas/sitemap/0.9"
MAX_URL_LENGTH = 2048
MAX_URLS = 50_000

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_URLSET_TAG = f"{{{SITEMAP_NAMESPACE}}}urlset"
_URL_TAG = f"{{{SITEMAP_NAMESPACE}}}url"
_LOC_TAG = f"{{{SITEMAP_NAMESPACE}}}loc"
_LASTMOD_TAG = f"{{{SITEMAP_NAMESPACE}}}lastmod"
_PRIORITY_TAG = f"{{{SITEMAP_NAMESPACE}}}priority"

# Same prolog rule as the JUnit parser: a DOCTYPE may only follow an optional
# XML declaration, comments, processing instructions and whitespace.
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)
# W3C Datetime: YYYY-MM-DD, optionally followed by a time and time zone.
_LASTMOD_RE = re.compile(
    r"\A\d{4}-\d{2}-\d{2}"
    r"(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?\Z"
)
# Priority is a decimal number in the closed interval [0.0, 1.0].
_PRIORITY_RE = re.compile(r"\A(?:0(?:\.\d+)?|1(?:\.0+)?)\Z")


class SitemapParseError(ValueError):
    """Raised when a sitemap document or one of its entries is invalid.

    The message describes the problem but never echoes document content.
    """


@dataclass(frozen=True)
class SitemapUrl:
    """One ``<url>`` entry of a sitemap.

    ``lastmod`` is the stripped W3C Datetime string as written in the document
    and ``priority`` is the parsed value in ``[0.0, 1.0]``; either is ``None``
    when the element is absent.
    """

    loc: str
    lastmod: str | None = None
    priority: float | None = None


def _local_text(element: ET.Element, tag: str, index: int) -> str | None:
    """Return the stripped text of the single child ``tag`` of ``element``.

    Returns ``None`` when the child is absent.  Raises when it occurs more than
    once or has no text.
    """
    matches = element.findall(tag)
    if not matches:
        return None
    if len(matches) > 1:
        raise SitemapParseError(
            f"<url> entry {index} has more than one <{_short(tag)}> element"
        )
    text = (matches[0].text or "").strip()
    if not text:
        raise SitemapParseError(
            f"<url> entry {index} has an empty <{_short(tag)}> element"
        )
    return text


def _short(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _validate_loc(value: str, index: int) -> str:
    if len(value) > MAX_URL_LENGTH:
        raise SitemapParseError(
            f"<url> entry {index} <loc> exceeds {MAX_URL_LENGTH} characters"
        )
    parts = urlsplit(value)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise SitemapParseError(
            f"<url> entry {index} <loc> is not an absolute http(s) URL"
        )
    return value


def _validate_lastmod(value: str, index: int) -> str:
    if _LASTMOD_RE.match(value) is None:
        raise SitemapParseError(
            f"<url> entry {index} <lastmod> is not a W3C Datetime value"
        )
    # Range-check the fields; fromisoformat rejects impossible dates and times.
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise SitemapParseError(
            f"<url> entry {index} <lastmod> is not a valid date or time"
        ) from None
    return value


def _validate_priority(value: str, index: int) -> float:
    if _PRIORITY_RE.match(value) is None:
        raise SitemapParseError(
            f"<url> entry {index} <priority> must be a number from 0.0 to 1.0"
        )
    return float(value)


def _url_entry(element: ET.Element, index: int) -> SitemapUrl:
    loc = _local_text(element, _LOC_TAG, index)
    if loc is None:
        raise SitemapParseError(f"<url> entry {index} has no <loc> element")
    lastmod = _local_text(element, _LASTMOD_TAG, index)
    priority = _local_text(element, _PRIORITY_TAG, index)
    return SitemapUrl(
        loc=_validate_loc(loc, index),
        lastmod=None if lastmod is None else _validate_lastmod(lastmod, index),
        priority=None if priority is None else _validate_priority(priority, index),
    )


def parse_sitemap_urlset(xml_text: str) -> list[SitemapUrl]:
    """Parse a sitemap ``<urlset>`` document into a list of :class:`SitemapUrl`.

    The root element must be ``<urlset>`` in the sitemap namespace.  Every
    ``<url>`` child must contain exactly one non-empty ``<loc>``, which must be
    an absolute http(s) URL of at most :data:`MAX_URL_LENGTH` characters, and
    may contain at most one ``<lastmod>`` and one ``<priority>``.  Entries are
    returned in document order.  A sitemap with no ``<url>`` entries yields an
    empty list.

    Empty or whitespace-only input is rejected because it is not a sitemap.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        SitemapParseError: if the document declares a DOCTYPE, is not
            well-formed XML, is not a sitemap ``<urlset>``, has more than
            :data:`MAX_URLS` entries, or contains an invalid entry.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise SitemapParseError("sitemap document is empty")
    if _DOCTYPE_RE.match(text):
        raise SitemapParseError(
            "sitemap XML with a DOCTYPE declaration is not supported"
        )
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise SitemapParseError(
            f"malformed sitemap XML at line {line}, column {column}"
        ) from None
    if root.tag != _URLSET_TAG:
        raise SitemapParseError(
            "root element is not a sitemap <urlset> in the sitemap namespace"
        )

    url_elements = root.findall(_URL_TAG)
    if len(url_elements) > MAX_URLS:
        raise SitemapParseError(f"sitemap has more than {MAX_URLS} entries")
    return [
        _url_entry(element, index)
        for index, element in enumerate(url_elements, start=1)
    ]
