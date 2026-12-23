"""Extract the channel title and ordered item records from RSS 2.0 documents.

:func:`parse_rss_feed` returns an :class:`RssFeed` holding the channel's
``<title>`` and one :class:`RssItem` per ``<item>`` (title, link and pubDate),
in document order.  Missing or blank child elements become ``None``; values
are whitespace-stripped.

The document is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying
a ``<!DOCTYPE>`` declaration are rejected before parsing, so no internal or
external entities are ever defined or expanded.  Error messages never include
document content.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

# A DOCTYPE may only appear in the prolog: after an optional XML declaration,
# comments, processing instructions and whitespace.
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)


@dataclass(frozen=True)
class RssItem:
    """One ``<item>`` of an RSS channel.

    Each field is ``None`` when the corresponding child element is absent or
    contains only whitespace.
    """

    title: str | None
    link: str | None
    pub_date: str | None


@dataclass(frozen=True)
class RssFeed:
    """The channel title and items of an RSS 2.0 document, in document order."""

    channel_title: str | None
    items: tuple[RssItem, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element, name: str) -> str | None:
    """Return the stripped text of the first direct child called ``name``."""
    for child in element:
        if _local_name(child.tag) == name:
            text = (child.text or "").strip()
            return text or None
    return None


def _item(element: ET.Element) -> RssItem:
    """Build an :class:`RssItem` from an ``<item>`` element."""
    return RssItem(
        title=_child_text(element, "title"),
        link=_child_text(element, "link"),
        pub_date=_child_text(element, "pubDate"),
    )


def parse_rss_feed(xml_text: str) -> RssFeed:
    """Parse an RSS 2.0 document into an :class:`RssFeed`.

    The root must be an ``<rss>`` element containing a ``<channel>``.  Only
    the channel's direct ``<title>`` and ``<item>`` children are read; each
    item yields its own direct ``<title>``, ``<link>`` and ``<pubDate>``
    children.  Items appear in document order.  Namespace prefixes are ignored.

    Empty or whitespace-only input is rejected, because it is not an RSS
    document.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the input is empty, declares a DOCTYPE, is not
            well-formed XML, or is not an RSS document with a channel.  The
            message never includes document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise ValueError("RSS document is empty")
    if _DOCTYPE_RE.match(text):
        raise ValueError("RSS document with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed RSS XML at line {line}, column {column}"
        ) from None

    if _local_name(root.tag) != "rss":
        raise ValueError("root element is not <rss>")
    channel = next(
        (child for child in root if _local_name(child.tag) == "channel"), None
    )
    if channel is None:
        raise ValueError("RSS document has no <channel> element")

    items = tuple(
        _item(child) for child in channel if _local_name(child.tag) == "item"
    )
    return RssFeed(channel_title=_child_text(channel, "title"), items=items)
