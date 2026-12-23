"""Parse standard XML sitemap ``<urlset>`` documents safely.

Each ``<url>`` entry is reduced to its ``loc``, ``lastmod`` and ``priority``
values, in document order.  Other children (``changefreq``, extension
namespaces such as image or news sitemaps) are ignored.

Safety
------
Parsing drives the standard library expat parser into an
:class:`xml.etree.ElementTree.TreeBuilder`, with expat hooks wired to reject
any ``<!DOCTYPE>`` or entity declaration, so neither entity expansion
("billion laughs") nor external entity resolution can occur.  Documents may
contain at most :data:`MAX_URLS` entries, the limit set by the sitemaps.org
protocol.

Validation
----------
- The root must be ``urlset`` in the sitemaps.org 0.9 namespace or in no
  namespace; ``url`` entries must share the root's namespace.
- ``loc`` is required exactly once, must be an absolute ``http``/``https``
  URL with a host and at most :data:`MAX_LOC_LENGTH` characters.
- ``lastmod`` is optional, at most once, and must be a W3C Datetime value
  (``YYYY``, ``YYYY-MM``, ``YYYY-MM-DD`` or a full timestamp with a
  timezone designator) naming a real calendar date and time.
- ``priority`` is optional, at most once, and must be a plain decimal
  between ``0.0`` and ``1.0`` inclusive.

Any violation raises :class:`SitemapParseError` (a :class:`ValueError`).
Only the Python standard library is used.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from typing import NoReturn
from urllib.parse import urlsplit
from xml.parsers import expat

__all__ = [
    "MAX_LOC_LENGTH",
    "MAX_URLS",
    "SITEMAP_NAMESPACE",
    "SitemapParseError",
    "SitemapUrl",
    "parse_sitemap_urlset",
]

SITEMAP_NAMESPACE = "http://www.sitemaps.org/schemas/sitemap/0.9"
MAX_URLS = 50_000
MAX_LOC_LENGTH = 2048

_LASTMOD_RE = re.compile(
    r"(?P<year>\d{4})"
    r"(?:-(?P<month>\d{2})"
    r"(?:-(?P<day>\d{2})"
    r"(?:T(?P<hour>\d{2}):(?P<minute>\d{2})"
    r"(?::(?P<second>\d{2})(?:\.\d+)?)?"
    r"(?P<tz>Z|[+-]\d{2}:\d{2}))?)?)?"
)
_PRIORITY_RE = re.compile(r"\d+(?:\.\d+)?|\.\d+")


class SitemapParseError(ValueError):
    """Raised when a sitemap document is unsafe, malformed or invalid."""


@dataclass(frozen=True)
class SitemapUrl:
    """A single ``<url>`` entry of a sitemap ``<urlset>``."""

    loc: str
    lastmod: str | None = None
    priority: float | None = None


def _reject_declaration(*_args: object) -> NoReturn:
    raise SitemapParseError("DOCTYPE and entity declarations are not allowed")


def _qualify(name: str) -> str:
    # expat reports namespaced names as "uri}local"; ElementTree uses "{uri}local".
    return f"{{{name}" if "}" in name else name


def _parse_root(document: str | bytes) -> ET.Element:
    builder = ET.TreeBuilder()
    parser = expat.ParserCreate(namespace_separator="}")
    parser.StartElementHandler = lambda name, _attrs: builder.start(_qualify(name), {})
    parser.EndElementHandler = lambda name: builder.end(_qualify(name))
    parser.CharacterDataHandler = builder.data
    parser.StartDoctypeDeclHandler = _reject_declaration
    parser.EntityDeclHandler = _reject_declaration
    parser.UnparsedEntityDeclHandler = _reject_declaration
    parser.ExternalEntityRefHandler = _reject_declaration
    try:
        parser.Parse(document, True)
    except expat.ExpatError as exc:
        raise SitemapParseError(f"malformed XML: {exc}") from exc
    return builder.close()


def _split_tag(tag: str) -> tuple[str, str]:
    if tag.startswith("{"):
        namespace, _, local = tag[1:].partition("}")
        return namespace, local
    return "", tag


def _single_text(url: ET.Element, tag: str, index: int) -> str | None:
    matches = url.findall(tag)
    name = _split_tag(tag)[1]
    if len(matches) > 1:
        raise SitemapParseError(f"url #{index}: <{name}> appears more than once")
    if not matches:
        return None
    return (matches[0].text or "").strip()


def _validate_loc(loc: str | None, index: int) -> str:
    if not loc:
        raise SitemapParseError(f"url #{index}: missing or empty <loc>")
    if len(loc) > MAX_LOC_LENGTH:
        raise SitemapParseError(
            f"url #{index}: <loc> exceeds {MAX_LOC_LENGTH} characters"
        )
    parts = urlsplit(loc)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise SitemapParseError(
            f"url #{index}: <loc> must be an absolute http(s) URL: {loc!r}"
        )
    return loc


def _validate_lastmod(lastmod: str, index: int) -> str:
    match = _LASTMOD_RE.fullmatch(lastmod)
    error = SitemapParseError(
        f"url #{index}: <lastmod> is not a valid W3C Datetime: {lastmod!r}"
    )
    if match is None:
        raise error
    fields = match.groupdict()
    try:
        datetime(
            int(fields["year"]),
            int(fields["month"] or 1),
            int(fields["day"] or 1),
            int(fields["hour"] or 0),
            int(fields["minute"] or 0),
            int(fields["second"] or 0),
        )
        tz = fields["tz"]
        if tz and tz != "Z" and (int(tz[1:3]) > 23 or int(tz[4:6]) > 59):
            raise ValueError(tz)
    except ValueError:
        raise error from None
    return lastmod


def _validate_priority(priority: str, index: int) -> float:
    if not _PRIORITY_RE.fullmatch(priority) or not 0.0 <= float(priority) <= 1.0:
        raise SitemapParseError(
            f"url #{index}: <priority> must be a decimal in [0.0, 1.0]: "
            f"{priority!r}"
        )
    return float(priority)


def parse_sitemap_urlset(document: str | bytes) -> list[SitemapUrl]:
    """Parse a sitemap ``<urlset>`` document into :class:`SitemapUrl` entries.

    Args:
        document: The XML text, as ``str`` or encoded ``bytes``.

    Returns:
        The ``<url>`` entries in document order.

    Raises:
        TypeError: if ``document`` is not ``str`` or ``bytes``.
        SitemapParseError: if the document declares a DOCTYPE or entities,
            is not well-formed, is not a ``urlset``, has more than
            :data:`MAX_URLS` entries, or any entry fails validation.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError(
            f"document must be str or bytes, not {type(document).__name__}"
        )
    root = _parse_root(document)
    namespace, local = _split_tag(root.tag)
    if local != "urlset" or namespace not in ("", SITEMAP_NAMESPACE):
        raise SitemapParseError(f"root element must be <urlset>, got {root.tag!r}")

    prefix = f"{{{namespace}}}" if namespace else ""
    urls = root.findall(f"{prefix}url")
    if len(urls) > MAX_URLS:
        raise SitemapParseError(f"sitemap has more than {MAX_URLS} <url> entries")

    entries: list[SitemapUrl] = []
    for index, url in enumerate(urls, start=1):
        loc = _validate_loc(_single_text(url, f"{prefix}loc", index), index)
        lastmod = _single_text(url, f"{prefix}lastmod", index)
        priority = _single_text(url, f"{prefix}priority", index)
        entries.append(
            SitemapUrl(
                loc=loc,
                lastmod=None if lastmod is None else _validate_lastmod(lastmod, index),
                priority=(
                    None if priority is None else _validate_priority(priority, index)
                ),
            )
        )
    return entries
