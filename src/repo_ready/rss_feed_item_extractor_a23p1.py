"""Safely extract the channel title and items from an RSS 2.0 document.

:func:`parse_rss_feed` returns an :class:`RSSFeed` holding the channel title
and one :class:`RSSItem` (title, link, pubDate) per ``<item>``, in document
order.

Documents carrying a ``<!DOCTYPE>`` declaration are rejected as soon as the
declaration is reached, so no internal or external entities are ever expanded
or fetched.  Error messages never include document content.

Only un-namespaced RSS elements are read, so extensions such as
``<atom:link>`` never stand in for ``<link>``.  Values are returned as text
with surrounding whitespace removed; links and dates are not validated or
reformatted.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from xml.parsers import expat

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_RSS_VERSION = "2.0"


@dataclass(frozen=True)
class RSSItem:
    """One feed item; a field is ``None`` when its element is absent or blank."""

    title: str | None
    link: str | None
    pub_date: str | None


@dataclass(frozen=True)
class RSSFeed:
    """A channel title (``None`` if absent or blank) and its ordered items."""

    title: str | None
    items: tuple[RSSItem, ...]


def _reject_doctype(*_args: object) -> None:
    """Abort parsing when a DOCTYPE declaration starts."""
    raise ValueError("RSS XML with a DOCTYPE declaration is not supported")


def _parse_xml(text: str) -> ET.Element:
    """Parse ``text`` into an element tree, refusing any DOCTYPE."""
    guard = expat.ParserCreate()
    guard.StartDoctypeDeclHandler = _reject_doctype
    try:
        guard.Parse(text, True)
        return ET.fromstring(text)
    except expat.ExpatError as exc:
        line, column = exc.lineno, exc.offset
    except ET.ParseError as exc:
        line, column = exc.position
    except UnicodeEncodeError:
        raise ValueError("malformed RSS XML: text is not valid Unicode") from None
    raise ValueError(f"malformed RSS XML at line {line}, column {column}")


def _child_text(parent: ET.Element, tag: str) -> str | None:
    """Return the stripped text of the first ``tag`` child, or ``None``."""
    child = parent.find(tag)
    if child is None:
        return None
    return "".join(child.itertext()).strip() or None


def parse_rss_feed(xml_text: str) -> RSSFeed:
    """Parse an RSS 2.0 document into an :class:`RSSFeed`.

    The root must be ``<rss version="2.0">`` with exactly one ``<channel>``
    child.  Items are the direct ``<item>`` children of the channel, kept in
    document order without de-duplication.  When an element is repeated, its
    first occurrence is used.  A leading byte order mark is ignored.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the input is empty or not well-formed XML, declares a
            DOCTYPE, is not RSS 2.0, or does not have exactly one channel.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise ValueError("RSS XML is empty")

    root = _parse_xml(text)
    if root.tag != "rss":
        raise ValueError("not an RSS document: root element must be <rss>")
    if root.get("version") != _RSS_VERSION:
        raise ValueError('unsupported RSS version: expected version="2.0"')
    channels = root.findall("channel")
    if len(channels) != 1:
        raise ValueError("RSS document must contain exactly one <channel>")
    channel = channels[0]

    return RSSFeed(
        title=_child_text(channel, "title"),
        items=tuple(
            RSSItem(
                title=_child_text(item, "title"),
                link=_child_text(item, "link"),
                pub_date=_child_text(item, "pubDate"),
            )
            for item in channel.findall("item")
        ),
    )
