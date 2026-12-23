"""Parse XML sitemap ``<urlset>`` documents into typed URL entries.

Only the standard library is used (``defusedxml`` is not a dependency), so
documents containing a ``<!DOCTYPE`` or ``<!ENTITY`` declaration are
rejected before parsing; with no DTD, :mod:`xml.etree.ElementTree` cannot
expand internal or external entities.

Each ``<url>`` element yields a :class:`SitemapUrl` with:

- ``loc``: required, an absolute ``http``/``https`` URL of at most 2048
  characters;
- ``lastmod``: optional W3C datetime (``YYYY``, ``YYYY-MM``, ``YYYY-MM-DD``
  or a full date-time with a timezone designator), kept as written;
- ``priority``: optional decimal between ``0.0`` and ``1.0``.

The root must be ``<urlset>`` in the sitemaps.org 0.9 namespace or in no
namespace; ``<url>``/``<loc>``/``<lastmod>``/``<priority>`` must share the
root's namespace.  Other elements (``<changefreq>``, extension namespaces)
are ignored.  Entries are returned in document order.  Any violation raises
:class:`SitemapParseError`.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlsplit

__all__ = [
    "MAX_LOC_LENGTH",
    "MAX_URLS",
    "SITEMAP_NAMESPACE",
    "SitemapParseError",
    "SitemapUrl",
    "parse_sitemap_urlset",
]

SITEMAP_NAMESPACE = "http://www.sitemaps.org/schemas/sitemap/0.9"
MAX_LOC_LENGTH = 2048
MAX_URLS = 50_000

_FORBIDDEN_DECLARATIONS = re.compile(r"<!(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_LASTMOD_RE = re.compile(
    r"\A(?P<year>\d{4})(?:-(?P<month>\d{2})(?:-(?P<day>\d{2})"
    r"(?P<time>T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2}))?)?)?\Z"
)
_PRIORITY_RE = re.compile(r"\A(?:\d+(?:\.\d+)?|\.\d+)\Z")


class SitemapParseError(ValueError):
    """Raised when a sitemap document is unsafe, malformed or invalid."""


@dataclass(frozen=True)
class SitemapUrl:
    """One ``<url>`` entry of a sitemap."""

    loc: str
    lastmod: str | None = None
    priority: float | None = None


def parse_sitemap_urlset(
    document: str | bytes, *, max_urls: int = MAX_URLS
) -> list[SitemapUrl]:
    """Parse a sitemap ``<urlset>`` document into entries in document order.

    Raises:
        TypeError: if ``document`` is not ``str``/``bytes`` or ``max_urls``
            is not an ``int``.
        ValueError: if ``max_urls`` is not positive.
        SitemapParseError: if the document is empty, declares a DTD or
            entity, is not well-formed, or violates the sitemap rules.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError(
            f"document must be str or bytes, not {type(document).__name__}"
        )
    if isinstance(max_urls, bool) or not isinstance(max_urls, int):
        raise TypeError(f"max_urls must be int, not {type(max_urls).__name__}")
    if max_urls < 1:
        raise ValueError(f"max_urls must be positive, got {max_urls}")

    if not document.strip():
        raise SitemapParseError("sitemap document is empty")
    if isinstance(document, bytes) and b"\x00" in document:
        # UTF-16/32 input would hide declarations from the check below.
        raise SitemapParseError("sitemap bytes must use an ASCII-compatible encoding")
    probe = (
        document.decode("latin-1") if isinstance(document, bytes) else document
    )
    if _FORBIDDEN_DECLARATIONS.search(probe):
        raise SitemapParseError(
            "sitemap with a DOCTYPE or ENTITY declaration is not supported"
        )

    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise SitemapParseError(f"sitemap is not well-formed XML: {exc}") from exc

    namespace, local = _split_tag(root.tag)
    if local != "urlset" or namespace not in ("", SITEMAP_NAMESPACE):
        raise SitemapParseError(f"root element must be <urlset>, got {root.tag!r}")
    prefix = f"{{{namespace}}}" if namespace else ""

    entries: list[SitemapUrl] = []
    for index, element in enumerate(root.findall(f"{prefix}url"), start=1):
        if len(entries) == max_urls:
            raise SitemapParseError(f"sitemap has more than {max_urls} <url> entries")
        entries.append(_parse_url(element, prefix, index))
    return entries


def _split_tag(tag: str) -> tuple[str, str]:
    if tag.startswith("{"):
        namespace, _, local = tag[1:].partition("}")
        return namespace, local
    return "", tag


def _child_text(element: ET.Element, tag: str, index: int) -> str | None:
    matches = element.findall(tag)
    if not matches:
        return None
    name = _split_tag(tag)[1]
    if len(matches) > 1:
        raise SitemapParseError(f"<url> #{index} has more than one <{name}>")
    child = matches[0]
    if len(child):
        raise SitemapParseError(f"<{name}> in <url> #{index} must contain only text")
    text = (child.text or "").strip()
    if not text:
        raise SitemapParseError(f"<{name}> in <url> #{index} is empty")
    return text


def _parse_url(element: ET.Element, prefix: str, index: int) -> SitemapUrl:
    loc = _child_text(element, f"{prefix}loc", index)
    if loc is None:
        raise SitemapParseError(f"<url> #{index} is missing <loc>")
    _validate_loc(loc, index)

    lastmod = _child_text(element, f"{prefix}lastmod", index)
    if lastmod is not None:
        _validate_lastmod(lastmod, index)

    raw_priority = _child_text(element, f"{prefix}priority", index)
    priority = None if raw_priority is None else _parse_priority(raw_priority, index)
    return SitemapUrl(loc=loc, lastmod=lastmod, priority=priority)


def _validate_loc(loc: str, index: int) -> None:
    if len(loc) > MAX_LOC_LENGTH:
        raise SitemapParseError(
            f"<loc> in <url> #{index} exceeds {MAX_LOC_LENGTH} characters"
        )
    if any(char.isspace() for char in loc):
        raise SitemapParseError(f"<loc> in <url> #{index} contains whitespace")
    try:
        parts = urlsplit(loc)
    except ValueError as exc:
        raise SitemapParseError(f"<loc> in <url> #{index} is not a URL: {exc}") from exc
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise SitemapParseError(
            f"<loc> in <url> #{index} must be an absolute http(s) URL: {loc!r}"
        )


def _validate_lastmod(lastmod: str, index: int) -> None:
    match = _LASTMOD_RE.match(lastmod)
    try:
        if match is None:
            raise ValueError("unrecognised format")
        if match["time"]:
            datetime.fromisoformat(lastmod)
        else:
            date(int(match["year"]), int(match["month"] or 1), int(match["day"] or 1))
    except ValueError as exc:
        raise SitemapParseError(
            f"<lastmod> in <url> #{index} is not a W3C datetime: {lastmod!r}"
        ) from exc


def _parse_priority(raw: str, index: int) -> float:
    if _PRIORITY_RE.match(raw):
        value = float(raw)
        if 0.0 <= value <= 1.0:
            return value
    raise SitemapParseError(
        f"<priority> in <url> #{index} must be a number between 0.0 and 1.0: {raw!r}"
    )
