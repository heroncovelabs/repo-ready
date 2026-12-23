"""Parse XML sitemap ``<urlset>`` documents into deterministic records.

Each ``<url>`` entry yields its ``loc``, ``lastmod`` and ``priority``.  The
``urlset`` root may use the sitemaps.org 0.9 namespace or no namespace.

Documents are parsed with the standard library only.  Any ``<!DOCTYPE>``
declaration is rejected as soon as the XML tokenizer reaches it, so no
internal or external entities are ever defined or expanded.  Error messages
never include document content.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from xml.parsers import expat

SITEMAP_NAMESPACE = "http://www.sitemaps.org/schemas/sitemap/0.9"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_XML_WHITESPACE = " \t\r\n"
_DECIMAL_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


class SitemapParseError(ValueError):
    """The document is not a safe, well-formed, valid sitemap ``urlset``."""


@dataclass(frozen=True)
class SitemapUrl:
    """One ``<url>`` entry of a sitemap.

    ``lastmod`` is the text as written, without surrounding whitespace.
    ``lastmod`` and ``priority`` are ``None`` when absent or empty.
    """

    loc: str
    lastmod: str | None = None
    priority: float | None = None


def _reject_doctype(*_: object) -> None:
    """Expat handler that aborts parsing at a DOCTYPE declaration."""
    raise SitemapParseError("sitemap XML with a DOCTYPE declaration is not supported")


def _parse_root(document: str | bytes) -> ET.Element:
    """Return the root element of a DOCTYPE-free, well-formed XML document."""
    # Namespace-aware, like ElementTree, so that namespace errors surface here.
    checker = expat.ParserCreate(namespace_separator="}")
    checker.StartDoctypeDeclHandler = _reject_doctype
    try:
        checker.Parse(document, True)
        return ET.fromstring(document)
    except SitemapParseError:
        raise
    except expat.ExpatError as exc:
        raise SitemapParseError(
            f"malformed sitemap XML at line {exc.lineno}, column {exc.offset}"
        ) from None
    except (LookupError, ValueError):
        raise SitemapParseError("sitemap XML has an unsupported encoding") from None


def _field_text(url: ET.Element, prefix: str, name: str, index: int) -> str | None:
    """Return the stripped text of one optional child of a ``<url>`` element."""
    matches = url.findall(f"{prefix}{name}")
    if not matches:
        return None
    if len(matches) > 1:
        raise SitemapParseError(f"url entry {index} has more than one <{name}>")
    if len(matches[0]):
        raise SitemapParseError(f"url entry {index} has elements inside <{name}>")
    return (matches[0].text or "").strip(_XML_WHITESPACE) or None


def _priority(text: str | None, index: int) -> float | None:
    """Convert ``<priority>`` text to a float between 0.0 and 1.0."""
    if text is None:
        return None
    if _DECIMAL_RE.fullmatch(text) is None or not 0.0 <= float(text) <= 1.0:
        raise SitemapParseError(
            f"url entry {index} has a <priority> that is not a number from 0.0 to 1.0"
        )
    return float(text)


def parse_sitemap(document: str | bytes) -> tuple[SitemapUrl, ...]:
    """Parse a sitemap ``<urlset>`` document.

    Entries are returned in document order, duplicates included.  Only direct
    ``<url>`` children of the root, and their direct ``<loc>``, ``<lastmod>``
    and ``<priority>`` children in the root's namespace, are read; other
    elements, such as image or news extensions, are ignored.  An empty
    ``urlset`` yields an empty tuple.

    Args:
        document: XML text, or encoded bytes whose encoding the XML parser
            can detect.

    Raises:
        TypeError: if ``document`` is neither ``str`` nor ``bytes``.
        SitemapParseError: (a ``ValueError``) if the document declares a
            DOCTYPE, is not well-formed, has an unsupported encoding, does not
            have a sitemap ``urlset`` root, or has a ``<url>`` entry with a
            missing or empty ``<loc>``, a repeated field, elements inside a
            field, or a priority outside 0.0 to 1.0.
    """
    if not isinstance(document, (str, bytes)):
        raise TypeError("document must be a str or bytes")
    if isinstance(document, str):
        document = document.removeprefix(_BOM)

    root = _parse_root(document)
    if root.tag == f"{{{SITEMAP_NAMESPACE}}}urlset":
        prefix = f"{{{SITEMAP_NAMESPACE}}}"
    elif root.tag == "urlset":
        prefix = ""
    else:
        raise SitemapParseError("root element is not a sitemap <urlset>")

    entries: list[SitemapUrl] = []
    for index, url in enumerate(root.findall(f"{prefix}url"), start=1):
        loc = _field_text(url, prefix, "loc", index)
        if loc is None:
            raise SitemapParseError(f"url entry {index} has a missing or empty <loc>")
        entries.append(
            SitemapUrl(
                loc=loc,
                lastmod=_field_text(url, prefix, "lastmod", index),
                priority=_priority(_field_text(url, prefix, "priority", index), index),
            )
        )
    return tuple(entries)
