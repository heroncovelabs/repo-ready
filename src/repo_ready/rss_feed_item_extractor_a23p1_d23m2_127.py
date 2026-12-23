"""Safe extraction of channel title and ordered item records from RSS 2.0 documents.

The parser accepts ``str`` or ``bytes`` input, rejects empty documents, rejects
any document carrying a DTD (``<!DOCTYPE``) or entity declaration to avoid
entity-expansion attacks, and returns deterministic, immutable results.

For every ``<item>`` directly under ``<rss><channel>``, the fields ``title``,
``link`` and ``pubDate`` are returned as stripped text, or ``None`` when the
element is absent or contains only whitespace. Items keep document order.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional, Tuple, Union

__all__ = ["RssParseError", "RssItem", "RssFeed", "parse_rss_feed"]


class RssParseError(ValueError):
    """Raised when the input is not a well-formed, safe RSS 2.0 document."""


@dataclass(frozen=True)
class RssItem:
    """One ``<item>`` record; absent or blank fields are ``None``."""

    title: Optional[str]
    link: Optional[str]
    pub_date: Optional[str]


@dataclass(frozen=True)
class RssFeed:
    """Channel title (or ``None``) plus the ordered items of the channel."""

    channel_title: Optional[str]
    items: Tuple[RssItem, ...]


_FORBIDDEN_MARKERS = (b"<!DOCTYPE", b"<!ENTITY")


def _to_bytes(document: Union[str, bytes]) -> bytes:
    if isinstance(document, bytes):
        data = document
    elif isinstance(document, str):
        data = document.encode("utf-8")
    else:
        raise RssParseError(
            f"document must be str or bytes, got {type(document).__name__}"
        )
    if not data.strip():
        raise RssParseError("document is empty")
    for marker in _FORBIDDEN_MARKERS:
        if marker in data:
            raise RssParseError("DTD and entity declarations are not allowed")
    return data


def _field(element: Optional[ET.Element]) -> Optional[str]:
    if element is None or element.text is None:
        return None
    text = element.text.strip()
    return text or None


def parse_rss_feed(document: Union[str, bytes]) -> RssFeed:
    """Parse an RSS 2.0 document and return its channel title and items.

    Raises:
        RssParseError: for non-string input, empty or whitespace-only input,
            DTD/entity declarations, malformed XML, a root element other than
            ``rss``, or a missing ``channel`` element.
    """
    data = _to_bytes(document)
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise RssParseError(f"malformed XML: {exc}") from exc

    if root.tag != "rss":
        raise RssParseError(f"root element must be 'rss', got {root.tag!r}")
    channel = root.find("channel")
    if channel is None:
        raise RssParseError("missing 'channel' element")

    items = tuple(
        RssItem(
            title=_field(item.find("title")),
            link=_field(item.find("link")),
            pub_date=_field(item.find("pubDate")),
        )
        for item in channel.findall("item")
    )
    return RssFeed(channel_title=_field(channel.find("title")), items=items)
