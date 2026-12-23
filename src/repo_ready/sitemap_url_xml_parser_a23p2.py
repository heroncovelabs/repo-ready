"""Parse XML sitemap ``<urlset>`` documents into deterministic entries.

Each ``<url>`` element yields a :class:`SitemapUrlEntry` holding its ``loc``
(required), ``lastmod`` and ``priority`` (both optional, ``None`` when absent).
Entries are returned in document order.

The document is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying
a ``<!DOCTYPE>`` declaration are rejected before parsing, so no internal or
external entities are ever defined or expanded.  Namespaces are ignored when
matching element names, so both namespaced and bare sitemaps are accepted.

Validation:

* ``loc`` must be an absolute ``http`` or ``https`` URL with no whitespace.
* ``lastmod`` must be a W3C datetime: ``YYYY-MM-DD`` optionally followed by
  ``THH:MM`` (or ``THH:MM:SS``) and an optional ``Z`` or ``+HH:MM``/``-HH:MM``
  zone designator.  Calendar and clock fields must be in range.
* ``priority`` must be a decimal number between ``0.0`` and ``1.0`` inclusive.
* Each ``<url>`` has exactly one ``loc``, at most one ``lastmod`` and at most
  one ``priority``.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlsplit

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_URLSET_TAG = "urlset"
_URL_TAG = "url"
_LOC_TAG = "loc"
_LASTMOD_TAG = "lastmod"
_PRIORITY_TAG = "priority"
_ALLOWED_SCHEMES = frozenset({"http", "https"})

# A DOCTYPE may only appear in the prolog: after an optional XML declaration,
# comments, processing instructions and whitespace.
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)
_LASTMOD_RE = re.compile(
    r"\A(?P<date>\d{4}-\d{2}-\d{2})"
    r"(?:T(?P<hour>\d{2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?"
    r"(?P<zone>Z|[+-]\d{2}:\d{2})?)?\Z"
)
_ZONE_RE = re.compile(r"\A[+-](?P<hours>\d{2}):(?P<minutes>\d{2})\Z")
_PRIORITY_RE = re.compile(r"\A\d+(?:\.\d+)?\Z")


@dataclass(frozen=True)
class SitemapUrlEntry:
    """One ``<url>`` entry of a sitemap.

    ``loc`` is the stripped absolute URL.  ``lastmod`` is the stripped W3C
    datetime text exactly as written, or ``None``.  ``priority`` is the parsed
    value in ``[0.0, 1.0]``, or ``None`` when the element is absent.
    """

    loc: str
    lastmod: str | None
    priority: float | None


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _validate_loc(value: str, position: int) -> str:
    """Return ``value`` if it is an absolute http(s) URL without whitespace."""
    if not value:
        raise ValueError(f"<url> entry {position} has an empty <loc>")
    if any(char.isspace() for char in value):
        raise ValueError(f"<url> entry {position} has whitespace in <loc>")
    parts = urlsplit(value)
    if parts.scheme.lower() not in _ALLOWED_SCHEMES or not parts.netloc:
        raise ValueError(
            f"<url> entry {position} <loc> must be an absolute http or https URL"
        )
    return value


def _validate_lastmod(value: str, position: int) -> str:
    """Return ``value`` if it is a valid W3C datetime, else raise ValueError."""
    message = f"<url> entry {position} has an invalid <lastmod>"
    match = _LASTMOD_RE.match(value)
    if match is None:
        raise ValueError(message)
    try:
        date.fromisoformat(match.group("date"))
    except ValueError:
        raise ValueError(message) from None

    hour = match.group("hour")
    if hour is not None:
        if int(hour) > 23 or int(match.group("minute")) > 59:
            raise ValueError(message)
        second = match.group("second")
        if second is not None and int(second) > 59:
            raise ValueError(message)
    zone = match.group("zone")
    if zone is not None and zone != "Z":
        zone_match = _ZONE_RE.match(zone)
        if zone_match is None or int(zone_match.group("hours")) > 23 or (
            int(zone_match.group("minutes")) > 59
        ):
            raise ValueError(message)
    return value


def _validate_priority(value: str, position: int) -> float:
    """Return the priority as a float in ``[0.0, 1.0]``, else raise ValueError."""
    message = f"<url> entry {position} has an invalid <priority>"
    if _PRIORITY_RE.match(value) is None:
        raise ValueError(message)
    priority = float(value)
    if not 0.0 <= priority <= 1.0:
        raise ValueError(message)
    return priority


def _single_child(url: ET.Element, name: str, position: int) -> ET.Element | None:
    """Return the only direct child called ``name``, or ``None`` if absent."""
    children = [child for child in url if _local_name(child.tag) == name]
    if len(children) > 1:
        raise ValueError(f"<url> entry {position} has more than one <{name}>")
    return children[0] if children else None


def _entry(url: ET.Element, position: int) -> SitemapUrlEntry:
    """Build a :class:`SitemapUrlEntry` from one ``<url>`` element."""
    loc_el = _single_child(url, _LOC_TAG, position)
    if loc_el is None:
        raise ValueError(f"<url> entry {position} is missing <loc>")
    loc = _validate_loc((loc_el.text or "").strip(), position)

    lastmod: str | None = None
    lastmod_el = _single_child(url, _LASTMOD_TAG, position)
    if lastmod_el is not None:
        lastmod = _validate_lastmod((lastmod_el.text or "").strip(), position)

    priority: float | None = None
    priority_el = _single_child(url, _PRIORITY_TAG, position)
    if priority_el is not None:
        priority = _validate_priority((priority_el.text or "").strip(), position)

    return SitemapUrlEntry(loc=loc, lastmod=lastmod, priority=priority)


def parse_sitemap_urlset(xml_text: str) -> tuple[SitemapUrlEntry, ...]:
    """Parse a sitemap ``<urlset>`` document into its ``<url>`` entries.

    Entries are returned in document order.  A ``<urlset>`` with no ``<url>``
    children yields an empty tuple.  Child elements other than ``<url>`` are
    ignored.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the text is empty, declares a DOCTYPE, is not
            well-formed XML, has a root other than ``urlset``, or any ``<url>``
            entry is invalid.  Messages never include document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise ValueError("sitemap XML document is empty")
    if _DOCTYPE_RE.match(text):
        raise ValueError("sitemap XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed sitemap XML at line {line}, column {column}"
        ) from None

    if _local_name(root.tag) != _URLSET_TAG:
        raise ValueError("sitemap XML root element must be <urlset>")

    entries: list[SitemapUrlEntry] = []
    for child in root:
        if _local_name(child.tag) == _URL_TAG:
            entries.append(_entry(child, len(entries) + 1))
    return tuple(entries)
