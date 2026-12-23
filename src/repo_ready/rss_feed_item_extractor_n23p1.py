"""Extract the channel title and ordered item records from an RSS 2.0 feed.

:func:`parse_rss_feed` returns an :class:`RssFeed` holding the channel title
and one :class:`RssItem` (title, link, pubDate) per ``<item>``, in document
order.

The feed is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying a
``<!DOCTYPE>`` declaration are rejected before parsing, so no internal or
external entities are ever defined or expanded.  Error messages never include
document content.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_RSS_VERSION = "2.0"

# A DOCTYPE may only appear in the prolog: after an optional XML declaration,
# comments, processing instructions and whitespace.
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class RssItem:
    """One ``<item>`` of a feed; a field is ``None`` when absent or blank."""

    title: str | None
    link: str | None
    pub_date: str | None


@dataclass(frozen=True)
class RssFeed:
    """The channel title and its items in document order."""

    channel_title: str
    items: tuple[RssItem, ...]


def _child_text(parent: ET.Element, tag: str) -> str | None:
    """Return the stripped text of the first un-namespaced ``tag`` child.

    Returns ``None`` when the child is missing or holds only whitespace.
    Namespaced extensions such as ``atom:link`` never match.
    """
    child = parent.find(tag)
    if child is None:
        return None
    text = "".join(child.itertext()).strip()
    return text or None


def _parse_item(item: ET.Element) -> RssItem:
    """Build an :class:`RssItem` from one ``<item>`` element."""
    return RssItem(
        title=_child_text(item, "title"),
        link=_child_text(item, "link"),
        pub_date=_child_text(item, "pubDate"),
    )


def parse_rss_feed(xml_text: str) -> RssFeed:
    """Parse an RSS 2.0 document into an :class:`RssFeed`.

    The root must be ``<rss version="2.0">`` with exactly one ``<channel>``
    child, and that channel must have a non-blank ``<title>``.  Only direct
    ``<item>`` children of the channel are returned, in document order.  All
    text is stripped of surrounding whitespace; item fields that are missing
    or blank are ``None``.  ``pubDate`` is returned verbatim (after
    stripping) and is not interpreted.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the input is empty, declares a DOCTYPE, is not
            well-formed XML, or is not a structurally valid RSS 2.0 feed.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise ValueError("RSS document is empty")
    if _DOCTYPE_RE.match(text):
        raise ValueError("RSS XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(f"malformed RSS XML at line {line}, column {column}") from None

    if root.tag != "rss":
        raise ValueError("root element must be <rss>")
    if root.get("version") != _RSS_VERSION:
        raise ValueError(f'<rss> version must be "{_RSS_VERSION}"')

    channels = root.findall("channel")
    if len(channels) != 1:
        raise ValueError(
            f"<rss> must contain exactly one <channel>, found {len(channels)}"
        )
    channel = channels[0]

    channel_title = _child_text(channel, "title")
    if channel_title is None:
        raise ValueError("<channel> must have a non-empty <title>")

    return RssFeed(
        channel_title=channel_title,
        items=tuple(_parse_item(item) for item in channel.findall("item")),
    )
