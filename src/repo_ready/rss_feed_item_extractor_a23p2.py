"""Extract the channel title and item records from RSS 2.0 XML documents.

Feeds are untrusted input.  Documents carrying a ``<!DOCTYPE>`` declaration are
rejected by the XML parser itself, in whatever encoding they arrive, so no
internal or external entities are ever defined or expanded.  Oversized
documents are rejected before parsing, nothing is fetched, and error messages
never include document content.

Only the un-namespaced RSS elements are read, so extensions such as
``<atom:link>`` or ``<media:title>`` are never mistaken for them.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from xml.parsers import expat

MAX_DOCUMENT_SIZE = 10 * 1024 * 1024
"""Largest accepted document, in characters for ``str`` or bytes for ``bytes``."""


@dataclass(frozen=True)
class RssItem:
    """One ``<item>``; a field is ``None`` when its element is absent.

    Values are stripped of surrounding whitespace but otherwise unaltered:
    ``pub_date`` is not parsed and ``link`` is not validated, so callers must
    treat both as untrusted text.
    """

    title: str | None
    link: str | None
    pub_date: str | None


@dataclass(frozen=True)
class RssFeed:
    """The channel title and items (in document order) of one feed."""

    title: str | None
    items: tuple[RssItem, ...]


class _DoctypeFound(Exception):
    """Raised from the parser callback to stop at a DOCTYPE declaration."""


def _reject_doctype(*_args: object) -> None:
    raise _DoctypeFound


def _parse_tree(document: str | bytes) -> ET.Element:
    """Build an element tree, refusing DOCTYPE declarations.

    Namespaced tags come out as ``uri}name``; plain tags are left as written.
    """
    builder = ET.TreeBuilder()
    parser = expat.ParserCreate(namespace_separator="}")
    parser.StartDoctypeDeclHandler = _reject_doctype
    parser.StartElementHandler = builder.start
    parser.EndElementHandler = builder.end
    parser.CharacterDataHandler = builder.data
    try:
        parser.Parse(document, True)
    except _DoctypeFound:
        raise ValueError(
            "RSS documents with a DOCTYPE declaration are not supported"
        ) from None
    except expat.ExpatError as exc:
        raise ValueError(
            f"malformed RSS XML at line {exc.lineno}, column {exc.offset}"
        ) from None
    except (LookupError, ValueError):
        # Unknown or unsupported encodings and unencodable characters.
        raise ValueError("RSS XML has an unsupported or invalid encoding") from None
    return builder.close()


def _child_text(element: ET.Element, tag: str) -> str | None:
    """Return the stripped text of the first ``tag`` child, if there is one."""
    child = element.find(tag)
    if child is None:
        return None
    return "".join(child.itertext()).strip()


def parse_rss_feed(document: str | bytes) -> RssFeed:
    """Parse an RSS 2.0 document into an :class:`RssFeed`.

    Pass ``bytes`` to have the encoding taken from the byte order mark or XML
    declaration.  Where an element is repeated, the first occurrence is used.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        ValueError: if the document is larger than :data:`MAX_DOCUMENT_SIZE`,
            declares a DOCTYPE, is not well-formed XML in a supported
            encoding, or is not RSS 2.0 with exactly one ``<channel>``.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be a str or bytes")
    if len(document) > MAX_DOCUMENT_SIZE:
        raise ValueError("RSS document is too large")
    if isinstance(document, str):
        document = document.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}")

    root = _parse_tree(document)
    if root.tag != "rss" or root.get("version") != "2.0":
        raise ValueError("document is not an RSS 2.0 feed")
    channels = root.findall("channel")
    if len(channels) != 1:
        raise ValueError("RSS 2.0 feed must contain exactly one channel")
    channel = channels[0]

    return RssFeed(
        title=_child_text(channel, "title"),
        items=tuple(
            RssItem(
                title=_child_text(item, "title"),
                link=_child_text(item, "link"),
                pub_date=_child_text(item, "pubDate"),
            )
            for item in channel.findall("item")
        ),
    )
