"""Parse XML sitemap ``<urlset>`` documents into normalized URL entries.

Each ``<url>`` child of the root ``<urlset>`` yields one :class:`SitemapUrl`
carrying its ``<loc>`` (required), ``<lastmod>`` and ``<priority>`` (both
optional, ``None`` when absent).  Entries are returned in document order.

The document is parsed with :mod:`xml.etree.ElementTree`.  Documents carrying
a ``<!DOCTYPE>`` declaration are rejected before parsing, so no internal or
external entities are ever defined or expanded.  Validation errors never echo
document content, so URLs written into a sitemap do not leak into messages.

Validation rules:

* ``<loc>`` must be an absolute ``http`` or ``https`` URL with a host.
* ``<lastmod>`` must be a W3C datetime: ``YYYY-MM-DD`` optionally followed by
  ``Thh:mm``, optional ``:ss`` and fraction, and an optional ``Z`` or
  ``+hh:mm``/``-hh:mm`` offset.  Calendar and clock values must be in range.
* ``<priority>`` must be a plain decimal number in the closed range 0.0-1.0.
"""

from __future__ import annotations

import datetime as _dt
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import urlsplit

SITEMAP_NAMESPACE = "http://www.sitemaps.org/schemas/sitemap/0.9"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

# A DOCTYPE may only appear in the prolog: after an optional XML declaration,
# comments, processing instructions and whitespace.
_DOCTYPE_RE = re.compile(
    r"\A\s*(?:<\?.*?\?>\s*|<!--.*?-->\s*)*<!DOCTYPE", re.DOTALL
)
_LASTMOD_RE = re.compile(
    r"\A(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"(?:T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2})"
    r"(?::(?P<second>[0-9]{2})(?:\.[0-9]+)?)?"
    r"(?P<tz>Z|[+-](?P<tzh>[0-9]{2}):(?P<tzm>[0-9]{2}))?)?\Z"
)
_PRIORITY_RE = re.compile(r"\A[0-9]+(?:\.[0-9]+)?\Z")


@dataclass(frozen=True)
class SitemapUrl:
    """One ``<url>`` entry of a sitemap.

    ``loc`` is the stripped absolute URL.  ``lastmod`` is the stripped W3C
    datetime string exactly as written, or ``None``.  ``priority`` is the
    parsed float in 0.0-1.0, or ``None``.
    """

    loc: str
    lastmod: str | None
    priority: float | None


def _split_tag(tag: object) -> tuple[str | None, str]:
    """Return ``(namespace, local_name)`` for an element tag."""
    if not isinstance(tag, str):  # comments and processing instructions
        return None, ""
    if tag.startswith("{"):
        namespace, _, local = tag[1:].partition("}")
        return namespace, local
    return None, tag


def _child_text(element: ET.Element, name: str) -> str | None:
    """Return the stripped text of the single direct ``<name>`` child.

    Returns ``None`` when the child is absent; raises if it is repeated.
    """
    matches = [
        child for child in element if _split_tag(child.tag)[1] == name
    ]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"<url> entry has more than one <{name}>")
    return (matches[0].text or "").strip()


def _validate_loc(value: str) -> str:
    """Require an absolute http or https URL with a host."""
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("<loc> must be an absolute http or https URL")
    return value


def _validate_lastmod(value: str) -> str:
    """Require a W3C datetime with in-range calendar and clock fields."""
    match = _LASTMOD_RE.match(value)
    if match is None:
        raise ValueError(
            "<lastmod> must be a W3C datetime such as YYYY-MM-DD "
            "or YYYY-MM-DDThh:mm:ss+hh:mm"
        )
    try:
        _dt.date(int(match["year"]), int(match["month"]), int(match["day"]))
    except ValueError:
        raise ValueError("<lastmod> has an invalid calendar date") from None
    if match["hour"] is not None:
        second = match["second"]
        if (
            int(match["hour"]) > 23
            or int(match["minute"]) > 59
            or (second is not None and int(second) > 59)
        ):
            raise ValueError("<lastmod> has an invalid time of day")
    if match["tzh"] is not None and (
        int(match["tzh"]) > 23 or int(match["tzm"]) > 59
    ):
        raise ValueError("<lastmod> has an invalid timezone offset")
    return value


def _validate_priority(value: str) -> float:
    """Require a plain decimal number in the closed range 0.0-1.0."""
    if _PRIORITY_RE.match(value) is None:
        raise ValueError("<priority> must be a decimal number between 0.0 and 1.0")
    priority = float(value)
    if priority > 1.0:
        raise ValueError("<priority> must be a decimal number between 0.0 and 1.0")
    return priority


def _parse_url(element: ET.Element) -> SitemapUrl:
    """Build a :class:`SitemapUrl` from one ``<url>`` element."""
    loc = _child_text(element, "loc")
    if loc is None:
        raise ValueError("<url> entry is missing <loc>")
    lastmod = _child_text(element, "lastmod")
    priority = _child_text(element, "priority")
    return SitemapUrl(
        loc=_validate_loc(loc),
        lastmod=None if lastmod is None else _validate_lastmod(lastmod),
        priority=None if priority is None else _validate_priority(priority),
    )


def parse_sitemap_xml(xml_text: str) -> tuple[SitemapUrl, ...]:
    """Parse a sitemap ``<urlset>`` document into its ``<url>`` entries.

    The root element must be ``<urlset>`` in the sitemap namespace or with no
    namespace.  Children other than ``<url>`` are ignored, and so are fields
    other than ``loc``, ``lastmod`` and ``priority`` inside each ``<url>``.
    A ``<urlset>`` without entries yields an empty tuple.

    Raises:
        TypeError: if ``xml_text`` is not a string.
        ValueError: if the input is empty, declares a DOCTYPE, is not
            well-formed XML, has the wrong root or namespace, or contains an
            invalid or incomplete ``<url>`` entry.  Messages never include
            document content.
    """
    if not isinstance(xml_text, str):
        raise TypeError("xml_text must be a str")
    text = xml_text.lstrip(_BOM)
    if not text.strip():
        raise ValueError("sitemap XML is empty")
    if _DOCTYPE_RE.match(text):
        raise ValueError("sitemap XML with a DOCTYPE declaration is not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        line, column = exc.position
        raise ValueError(
            f"malformed sitemap XML at line {line}, column {column}"
        ) from None

    namespace, local = _split_tag(root.tag)
    if local != "urlset":
        raise ValueError("sitemap root element must be <urlset>")
    if namespace not in (None, SITEMAP_NAMESPACE):
        raise ValueError("sitemap <urlset> has an unsupported namespace")

    return tuple(
        _parse_url(element)
        for element in root
        if _split_tag(element.tag)[1] == "url"
    )
