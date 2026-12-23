"""Parse standard XML sitemap ``<urlset>`` documents.

Each ``<url>`` entry yields a :class:`SitemapUrl` carrying its ``loc``,
``lastmod`` and ``priority`` values in document order.  Other child elements
(``changefreq``, image/news extensions, ...) are ignored.

Documents are parsed with :mod:`xml.etree.ElementTree`.  Because the
standard-library parser expands internal entities, any ``<!DOCTYPE`` or
``<!ENTITY`` declaration is rejected before parsing, which rules out
entity-expansion ("billion laughs") and external-entity attacks.  Byte input
must be UTF-8 (as the sitemap protocol requires) so that the declaration
check cannot be bypassed by an alternative encoding.

Validation follows the sitemaps.org protocol:

- the root element must be ``urlset`` in the sitemap namespace (or in no
  namespace at all), and ``url``/``loc``/``lastmod``/``priority`` must share
  the root's namespace;
- ``loc`` is required, unique per entry, an absolute ``http``/``https`` URL
  and at most 2048 characters long;
- ``lastmod`` is optional and must be a W3C Datetime (``YYYY``,
  ``YYYY-MM``, ``YYYY-MM-DD`` or a full date-time with a timezone);
- ``priority`` is optional and must be a decimal between 0.0 and 1.0.

Every violation raises :class:`SitemapParseError` (a :class:`ValueError`).
"""

from __future__ import annotations

import datetime
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MAX_LOC_LENGTH",
    "MAX_URLS",
    "SITEMAP_NAMESPACE",
    "SitemapParseError",
    "SitemapUrl",
    "parse_sitemap",
]

SITEMAP_NAMESPACE = "http://www.sitemaps.org/schemas/sitemap/0.9"
MAX_LOC_LENGTH = 2048
MAX_URLS = 50_000

_DECLARATION_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_W3C_DATETIME_RE = re.compile(
    r"(?P<year>\d{4})"
    r"(?:-(?P<month>\d{2})"
    r"(?:-(?P<day>\d{2})"
    r"(?:T(?P<hour>\d{2}):(?P<minute>\d{2})"
    r"(?::(?P<second>\d{2})(?:\.\d+)?)?"
    r"(?P<tz>Z|[+-]\d{2}:\d{2}))?"
    r")?)?"
)
_PRIORITY_RE = re.compile(r"\d+(?:\.\d+)?|\.\d+")


class SitemapParseError(ValueError):
    """Raised when a sitemap document is unsafe, malformed or invalid."""


@dataclass(frozen=True)
class SitemapUrl:
    """One ``<url>`` entry of a sitemap."""

    loc: str
    lastmod: str | None = None
    priority: float | None = None


def parse_sitemap(document: str | bytes, *, max_urls: int = MAX_URLS) -> list[SitemapUrl]:
    """Parse a sitemap ``<urlset>`` document into its URL entries.

    Args:
        document: The XML text, or UTF-8 encoded bytes.
        max_urls: Maximum number of ``<url>`` entries accepted.

    Returns:
        The entries in document order.

    Raises:
        TypeError: if ``document`` is not ``str``/``bytes`` or ``max_urls``
            is not an ``int``.
        SitemapParseError: if the document is unsafe, malformed or violates
            the sitemap protocol.
    """
    if not isinstance(max_urls, int) or isinstance(max_urls, bool):
        raise TypeError("max_urls must be an int")
    if max_urls < 1:
        raise SitemapParseError("max_urls must be at least 1")
    text = _decode(document)
    if not text.strip():
        raise SitemapParseError("sitemap document is empty")
    if _DECLARATION_RE.search(text):
        raise SitemapParseError("DOCTYPE and ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise SitemapParseError(f"malformed XML: {exc}") from exc

    namespace, local = _split_tag(root.tag)
    if local != "urlset" or namespace not in ("", SITEMAP_NAMESPACE):
        raise SitemapParseError(f"root element must be <urlset>, got <{root.tag}>")
    prefix = f"{{{namespace}}}" if namespace else ""

    entries: list[SitemapUrl] = []
    for index, element in enumerate(root.iterfind(f"{prefix}url"), start=1):
        if len(entries) == max_urls:
            raise SitemapParseError(f"sitemap exceeds {max_urls} URL entries")
        entries.append(_parse_url(element, prefix, index))
    return entries


def _decode(document: str | bytes) -> str:
    if isinstance(document, str):
        return document
    if isinstance(document, (bytes, bytearray)):
        try:
            return bytes(document).decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise SitemapParseError("sitemap bytes must be UTF-8 encoded") from exc
    raise TypeError(f"document must be str or bytes, got {type(document).__name__}")


def _split_tag(tag: str) -> tuple[str, str]:
    if tag.startswith("{"):
        namespace, _, local = tag[1:].partition("}")
        return namespace, local
    return "", tag


def _parse_url(element: ET.Element, prefix: str, index: int) -> SitemapUrl:
    loc = _single_text(element, f"{prefix}loc", "loc", index)
    if loc is None:
        raise SitemapParseError(f"<url> #{index} is missing <loc>")
    lastmod = _single_text(element, f"{prefix}lastmod", "lastmod", index)
    priority = _single_text(element, f"{prefix}priority", "priority", index)
    return SitemapUrl(
        loc=_validate_loc(loc, index),
        lastmod=None if lastmod is None else _validate_lastmod(lastmod, index),
        priority=None if priority is None else _validate_priority(priority, index),
    )


def _single_text(element: ET.Element, tag: str, name: str, index: int) -> str | None:
    matches = element.findall(tag)
    if not matches:
        return None
    if len(matches) > 1:
        raise SitemapParseError(f"<url> #{index} has more than one <{name}>")
    value = (matches[0].text or "").strip()
    if not value:
        raise SitemapParseError(f"<url> #{index} has an empty <{name}>")
    return value


def _validate_loc(loc: str, index: int) -> str:
    if len(loc) > MAX_LOC_LENGTH:
        raise SitemapParseError(
            f"<url> #{index} <loc> exceeds {MAX_LOC_LENGTH} characters"
        )
    parts = urlsplit(loc)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise SitemapParseError(
            f"<url> #{index} <loc> must be an absolute http(s) URL: {loc!r}"
        )
    if any(char.isspace() for char in loc):
        raise SitemapParseError(f"<url> #{index} <loc> contains whitespace: {loc!r}")
    return loc


def _validate_lastmod(lastmod: str, index: int) -> str:
    match = _W3C_DATETIME_RE.fullmatch(lastmod)
    if match is None:
        raise SitemapParseError(
            f"<url> #{index} <lastmod> is not a W3C Datetime: {lastmod!r}"
        )
    fields = match.groupdict()
    try:
        datetime.date(
            int(fields["year"]), int(fields["month"] or 1), int(fields["day"] or 1)
        )
        datetime.time(
            int(fields["hour"] or 0),
            int(fields["minute"] or 0),
            int(fields["second"] or 0),
        )
        tz = fields["tz"]
        if tz and tz != "Z":
            datetime.time(int(tz[1:3]), int(tz[4:6]))
    except ValueError as exc:
        raise SitemapParseError(
            f"<url> #{index} <lastmod> is out of range: {lastmod!r}"
        ) from exc
    return lastmod


def _validate_priority(priority: str, index: int) -> float:
    if _PRIORITY_RE.fullmatch(priority) is None:
        raise SitemapParseError(
            f"<url> #{index} <priority> is not a decimal number: {priority!r}"
        )
    value = float(priority)
    if not 0.0 <= value <= 1.0:
        raise SitemapParseError(
            f"<url> #{index} <priority> must be between 0.0 and 1.0: {priority!r}"
        )
    return value
