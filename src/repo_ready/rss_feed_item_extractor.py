"""Safely extract the channel title and item records from an RSS 2.0 document.

Documents containing a ``<!DOCTYPE>`` or ``<!ENTITY>`` declaration are
rejected before parsing, so entities are never defined or expanded.  Items are
returned in document order.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass


class RssParseError(ValueError):
    """Raised when the input is not a valid, safe RSS 2.0 document."""


@dataclass(frozen=True)
class RssItem:
    """One feed item; absent or empty fields are ``None``."""

    title: str | None
    link: str | None
    pub_date: str | None


@dataclass(frozen=True)
class RssFeed:
    """Parsed feed: channel title and ordered items."""

    title: str
    items: tuple[RssItem, ...]


_FORBIDDEN_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)", re.IGNORECASE)


def _child_text(parent: ET.Element, tag: str) -> str | None:
    """Return the stripped text of the first direct child ``tag`` or None."""
    child = parent.find(tag)
    if child is None:
        return None
    text = "".join(child.itertext()).strip()
    return text or None


def parse_rss(document: str | bytes) -> RssFeed:
    """Parse an RSS 2.0 document into an :class:`RssFeed`.

    Raises :class:`RssParseError` for non-str/bytes input, empty input,
    DOCTYPE/ENTITY declarations, malformed XML, a root other than
    ``<rss version="2.0">``, a missing ``<channel>`` or a missing channel
    title.
    """
    if isinstance(document, bytes):
        raw = document
        probe = document.decode("utf-8", errors="replace")
    elif isinstance(document, str):
        probe = document
        raw = document.encode("utf-8")
    else:
        raise RssParseError("document must be str or bytes")
    if not probe.strip():
        raise RssParseError("document is empty")
    # Also catch UTF-16 style input where NULs separate characters.
    if _FORBIDDEN_RE.search(probe.replace("\x00", "")):
        raise RssParseError("DOCTYPE and ENTITY declarations are not allowed")
    if isinstance(document, str):
        # Avoid encoding-declaration conflicts for str input.
        raw = re.sub(
            r"\A\s*<\?xml[^>]*\?>", "", document, count=1
        ).encode("utf-8")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise RssParseError(f"malformed XML: {exc}") from exc

    if root.tag != "rss":
        raise RssParseError("root element must be <rss>")
    if root.get("version") != "2.0":
        raise RssParseError('<rss> version must be "2.0"')
    channels = root.findall("channel")
    if len(channels) != 1:
        raise RssParseError("<rss> must contain exactly one <channel>")
    channel = channels[0]
    title = _child_text(channel, "title")
    if title is None:
        raise RssParseError("channel is missing a title")
    items = tuple(
        RssItem(
            title=_child_text(item, "title"),
            link=_child_text(item, "link"),
            pub_date=_child_text(item, "pubDate"),
        )
        for item in channel.findall("item")
    )
    return RssFeed(title=title, items=items)
