"""Safe, deterministic extraction of RSS 2.0 channel and item metadata.

``parse_rss_feed`` reads an RSS 2.0 document and returns the channel title and
the ordered ``title``/``link``/``pubDate`` records of its ``<item>`` elements.

The parser is built directly on :mod:`xml.parsers.expat` so that it can refuse
document type declarations outright.  Feeds that carry a ``<!DOCTYPE>`` (and
therefore may declare entities, the basis of "billion laughs" and external
entity attacks) are rejected before any content is interpreted.  Only the
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union
from xml.parsers import expat

__all__ = [
    "FeedDocument",
    "FeedItem",
    "RssFeedError",
    "parse_rss_feed",
]

_ITEM_FIELDS = ("title", "link", "pubDate")


class RssFeedError(ValueError):
    """Raised when the input is not a well-formed, safe RSS 2.0 document."""


@dataclass(frozen=True)
class FeedItem:
    """One ``<item>`` of the channel; missing or blank fields are ``None``."""

    title: Optional[str]
    link: Optional[str]
    pub_date: Optional[str]


@dataclass(frozen=True)
class FeedDocument:
    """Channel title plus the items in document order."""

    channel_title: Optional[str]
    items: tuple[FeedItem, ...]


@dataclass
class _Node:
    """Minimal element tree node used while the document is streamed.

    ``content`` keeps character data (``str``) and child elements (``_Node``)
    interleaved in document order, so mixed content is reassembled correctly.
    """

    name: str
    parent: Optional["_Node"]
    content: list[Union[str, "_Node"]] = field(default_factory=list)

    @property
    def children(self) -> list["_Node"]:
        return [part for part in self.content if isinstance(part, _Node)]


def parse_rss_feed(source: str | bytes) -> FeedDocument:
    """Parse an RSS 2.0 document and extract its channel title and items.

    Args:
        source: The complete XML document as ``str`` or UTF-8/encoded ``bytes``.

    Returns:
        A :class:`FeedDocument` whose items keep the document order.  Text is
        whitespace-stripped; an absent or blank element yields ``None``.

    Raises:
        TypeError: If ``source`` is neither ``str`` nor ``bytes``.
        RssFeedError: If the document is malformed, contains a DTD, is not an
            ``rss`` document, or does not contain exactly one ``channel``.
    """
    if isinstance(source, str):
        payload: bytes = source.encode("utf-8")
    elif isinstance(source, (bytes, bytearray)):
        payload = bytes(source)
    else:
        raise TypeError(
            f"source must be str or bytes, not {type(source).__name__}"
        )

    root = _build_tree(payload)
    if root.name != "rss":
        raise RssFeedError(f"root element must be 'rss', found {root.name!r}")

    channels = [child for child in root.children if child.name == "channel"]
    if len(channels) != 1:
        raise RssFeedError(
            f"expected exactly one channel element, found {len(channels)}"
        )
    channel = channels[0]

    items = tuple(
        _extract_item(child)
        for child in channel.children
        if child.name == "item"
    )
    return FeedDocument(
        channel_title=_direct_text(channel, "title"),
        items=items,
    )


def _build_tree(payload: bytes) -> _Node:
    """Stream ``payload`` through expat and return the synthetic root node.

    The returned node is a container; its single child is the document root.
    """

    def reject_doctype(*_args: object) -> None:
        raise RssFeedError("document type declarations are not allowed")

    container = _Node(name="", parent=None)
    current = container

    def start(name: str, _attrs: dict[str, str]) -> None:
        nonlocal current
        node = _Node(name=name, parent=current)
        current.content.append(node)
        current = node

    def end(_name: str) -> None:
        nonlocal current
        if current.parent is None:  # pragma: no cover - expat keeps tags balanced
            raise RssFeedError("unbalanced element nesting")
        current = current.parent

    def characters(data: str) -> None:
        current.content.append(data)

    parser = expat.ParserCreate(encoding="utf-8")
    parser.buffer_text = True
    parser.StartDoctypeDeclHandler = reject_doctype
    parser.EntityDeclHandler = reject_doctype
    parser.ExternalEntityRefHandler = reject_doctype
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = characters
    try:
        parser.Parse(payload, True)
    except RssFeedError:
        raise
    except expat.ExpatError as exc:
        raise RssFeedError(f"malformed XML: {exc}") from exc

    if len(container.children) != 1:
        raise RssFeedError("document must have exactly one root element")
    return container.children[0]


def _extract_item(item: _Node) -> FeedItem:
    return FeedItem(
        title=_direct_text(item, "title"),
        link=_direct_text(item, "link"),
        pub_date=_direct_text(item, "pubDate"),
    )


def _direct_text(parent: _Node, name: str) -> Optional[str]:
    """Return stripped text of the first direct child called ``name``."""
    for child in parent.children:
        if child.name == name:
            value = _full_text(child).strip()
            return value or None
    return None


def _full_text(node: _Node) -> str:
    """Concatenate all character data under ``node``, in document order."""
    parts: list[str] = []
    stack: list[Union[str, _Node]] = [node]
    while stack:
        part = stack.pop()
        if isinstance(part, str):
            parts.append(part)
        else:
            stack.extend(reversed(part.content))
    return "".join(parts)
