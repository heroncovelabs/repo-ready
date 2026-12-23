"""Extract the channel title and ordered item records from RSS 2.0 documents.

:func:`parse_rss_feed` returns a :class:`RssFeed` holding the ``<channel>``
title and one :class:`RssItem` per ``<item>`` child of the channel, in
document order.  Each item exposes ``title``, ``link`` and ``pub_date``; a
missing or empty child element yields ``None`` for that field.  Text values
are whitespace-stripped and otherwise returned verbatim (``pubDate`` is not
re-parsed, so the output is fully deterministic).

Documents carrying a ``<!DOCTYPE>`` declaration are rejected before parsing,
so no internal or external entities are ever defined or expanded.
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
    """One ``<item>`` of an RSS channel; absent fields are ``None``."""

    title: str | None
    link: str | None
    pub_date: str | None


@dataclass(frozen=True)
class RssFeed:
    """The channel title and the items of an RSS 2.0 document, in order."""

    channel_title: str
    items: tuple[RssItem, ...]


def _local_name(tag: object) -> str:
    """Return an element tag without any ``{namespace}`` prefix."""
    if not isinstance(tag, str):  # comments and processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element, name: str) -> str | None:
    """Return the stripped text of the first direct child called ``name``.

    Returns ``None`` when the child is absent or its text is empty.
    """
    for child in element:
        if _local_name(child.tag) == name:
            text = (child.text or "").strip()
            return text or None
    return None


def _item(element: ET.Element) -> RssItem:
    """Build an :class:`RssItem` from one ``<item>`` element."""
    return RssItem(
        title=_child_text(element, "title"),
        link=_child_text(element, "link"),
        pub_date=_child_text(element, "pubDate"),
    )


def parse_rss_feed(xml_text: str) -> RssFeed:
    """Parse an RSS 2.0 document into an :class:`RssFeed`.

    The root element must be ``<rss>`` with a ``<channel>`` child carrying a
    non-empty ``<title>``.  Items are the ``<channel>``'s direct ``<item>``
    children, in document order; nested elements are not searched.  Namespace
    prefixes are ignored when matching element names.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the input is empty or whitespace-only, declares a
            DOCTYPE, is not well-formed XML, is not an ``<rss>`` document with
            a ``<channel>``, or the channel has no non-empty title.  Messages
            never include document content.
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
        raise ValueError("root element must be <rss>")
    channels = [child for child in root if _local_name(child.tag) == "channel"]
    if not channels:
        raise ValueError("<rss> document has no <channel> element")
    channel = channels[0]

    channel_title = _child_text(channel, "title")
    if channel_title is None:
        raise ValueError("<channel> has no non-empty <title>")

    items = tuple(
        _item(child) for child in channel if _local_name(child.tag) == "item"
    )
    return RssFeed(channel_title=channel_title, items=items)
