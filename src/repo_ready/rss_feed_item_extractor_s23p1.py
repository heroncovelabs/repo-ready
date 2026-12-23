"""Extract the channel title and ordered item records from RSS 2.0 documents.

``parse_rss_feed(document)`` parses one RSS 2.0 document with
:mod:`xml.etree.ElementTree` and returns an :class:`RssFeed` holding the
channel title and one :class:`FeedItem` per ``<item>`` element of the
channel, in document order.

Document shape
    The root element must be ``<rss version="2.0">`` and must contain exactly
    one ``<channel>``.  The channel must have a non-blank ``<title>``.  Each
    ``<item>`` of the channel may carry ``<title>``, ``<link>`` and
    ``<pubDate>`` children; a missing or blank child is reported as ``None``.
    Text is stripped of surrounding whitespace.  Dates are returned as the
    text found in the document; they are not parsed.

Safety
    Documents containing a DTD (``<!DOCTYPE``) are rejected before parsing, so
    no entity declarations are ever expanded.

Errors
    Blank documents, values that are neither ``str`` nor ``bytes``, malformed
    XML, DTD declarations and any structural violation raise ``ValueError``
    with a message describing the problem.  Document contents are not echoed.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

__all__ = ["FeedItem", "RssFeed", "parse_rss_feed"]

_RSS_VERSION = "2.0"


@dataclass(frozen=True)
class FeedItem:
    """One ``<item>`` of an RSS channel; absent or blank fields are ``None``."""

    title: str | None
    link: str | None
    pub_date: str | None


@dataclass(frozen=True)
class RssFeed:
    """The channel title and the ordered items of one RSS 2.0 document."""

    channel_title: str
    items: tuple[FeedItem, ...]


def parse_rss_feed(document: str | bytes) -> RssFeed:
    """Return the channel title and ordered items of an RSS 2.0 ``document``.

    Raises ``ValueError`` for blank input, non-text input, malformed XML,
    documents with a DTD, and any structure other than a single-channel
    ``rss`` version 2.0 feed with a titled channel.
    """
    if not isinstance(document, (str, bytes)):
        raise ValueError("document must be str or bytes")
    if not document.strip():
        raise ValueError("document must not be blank")
    marker: str | bytes = "<!doctype" if isinstance(document, str) else b"<!doctype"
    if marker in document.lower():
        raise ValueError("document must not contain a DTD declaration")
    try:
        root = ET.fromstring(document)
    except (ET.ParseError, ValueError) as error:
        raise ValueError("document is not well-formed XML") from error

    if root.tag != "rss":
        raise ValueError("root element must be <rss>")
    if (root.get("version") or "").strip() != _RSS_VERSION:
        raise ValueError(f"rss version must be {_RSS_VERSION}")

    channels = root.findall("channel")
    if len(channels) != 1:
        raise ValueError("rss document must contain exactly one <channel>")
    channel = channels[0]

    channel_title = _text(channel, "title")
    if channel_title is None:
        raise ValueError("channel must have a non-blank <title>")

    items = tuple(
        FeedItem(
            title=_text(element, "title"),
            link=_text(element, "link"),
            pub_date=_text(element, "pubDate"),
        )
        for element in channel.findall("item")
    )
    return RssFeed(channel_title=channel_title, items=items)


def _text(element: ET.Element, tag: str) -> str | None:
    """Return the stripped text of the first direct ``tag`` child, or ``None``."""
    child = element.find(tag)
    if child is None:
        return None
    text = "".join(child.itertext()).strip()
    return text or None
