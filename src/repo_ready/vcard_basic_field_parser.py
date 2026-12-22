"""Extract basic contact fields from vCard 3.0 and 4.0 documents.

:func:`parse_vcards` unfolds content lines as described in RFC 6350 section
3.2 (a line break followed by one space or tab is removed) and returns one
:class:`VCard` per ``BEGIN:VCARD`` / ``END:VCARD`` block, holding its ``FN``,
``ORG``, ``TEL`` and ``EMAIL`` values in document order.

Property names are case-insensitive, group prefixes (``item1.EMAIL``) and
parameters are accepted and discarded, and all other properties are ignored.
The text escapes ``\\\\``, ``\\,``, ``\\;``, ``\\n`` and ``\\N`` are decoded;
any other backslash sequence is kept as written.  A vCard 4.0 ``TEL`` URI
keeps its ``tel:`` scheme.  Error messages give line numbers but never include
document content, so contact details do not leak into logs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_VERSIONS = frozenset({"3.0", "4.0"})

# Only CR and LF end a line; str.splitlines() would also split on characters
# such as U+2028 that are legal inside a value.
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
# Quoted parameter values may contain ":" and ";".
_CONTENT_LINE_RE = re.compile(
    r"\A(?:[A-Za-z0-9-]+\.)?(?P<name>[A-Za-z0-9-]+)"
    r'(?:;(?:"[^"]*"|[^";:])*)*'
    r":(?P<value>.*)\Z",
    re.DOTALL,
)
_ESCAPE_RE = re.compile(r"\\([\\,;nN])")
# An escape pair (kept whole) or a structured-value separator.
_COMPONENT_TOKEN_RE = re.compile(r"\\.|;|[^\\;]+|\\", re.DOTALL)


@dataclass(frozen=True)
class VCard:
    """The basic fields of one vCard, each in document order.

    Every ``org`` entry is one ``ORG`` property split into its components
    (organization name followed by any units).  Empty values are omitted, but
    empty components inside a non-empty ``ORG`` are kept to preserve position.
    """

    version: str
    fn: tuple[str, ...]
    org: tuple[tuple[str, ...], ...]
    tel: tuple[str, ...]
    email: tuple[str, ...]


def _unfold(text: str) -> list[tuple[int, str]]:
    """Return logical lines paired with their first physical line number."""
    logical: list[tuple[int, list[str]]] = []
    for number, line in enumerate(_LINE_BREAK_RE.split(text), start=1):
        if line.startswith((" ", "\t")):
            if not logical:
                raise ValueError(f"continuation without a preceding line at line {number}")
            logical[-1][1].append(line[1:])
        else:
            logical.append((number, [line]))
    return [(number, "".join(parts)) for number, parts in logical]


def _unescape(value: str) -> str:
    """Decode the RFC 6350 text escapes in ``value``."""
    return _ESCAPE_RE.sub(
        lambda match: "\n" if match.group(1) in "nN" else match.group(1), value
    )


def _components(value: str) -> tuple[str, ...]:
    """Split a structured value on unescaped semicolons and decode each part."""
    parts: list[list[str]] = [[]]
    for token in _COMPONENT_TOKEN_RE.findall(value):
        if token == ";":
            parts.append([])
        else:
            parts[-1].append(token)
    return tuple(_unescape("".join(part)) for part in parts)


def _build_card(properties: list[tuple[str, str]], end_line: int) -> VCard:
    """Assemble a :class:`VCard` from the ``(name, value)`` pairs of a block."""
    versions = [value.strip() for name, value in properties if name == "VERSION"]
    if len(versions) != 1 or versions[0] not in _VERSIONS:
        raise ValueError(
            f"vCard ending at line {end_line} must declare VERSION 3.0 or 4.0 once"
        )

    def texts(wanted: str) -> tuple[str, ...]:
        return tuple(
            _unescape(value) for name, value in properties if name == wanted and value
        )

    organizations = (_components(value) for name, value in properties if name == "ORG")
    return VCard(
        version=versions[0],
        fn=texts("FN"),
        org=tuple(units for units in organizations if any(units)),
        tel=texts("TEL"),
        email=texts("EMAIL"),
    )


def parse_vcards(data: str | bytes) -> tuple[VCard, ...]:
    """Parse every vCard in ``data``.

    ``bytes`` input is read as UTF-8 and unfolded before each logical line is
    decoded, so a fold that splits a multi-octet character is repaired.  A
    leading byte order mark and blank lines are ignored.  Empty input yields
    an empty tuple.

    Raises:
        TypeError: if ``data`` is neither ``str`` nor ``bytes``.
        ValueError: on invalid UTF-8, a malformed content line, content
            outside a vCard, a nested or unterminated vCard, or a missing,
            repeated or unsupported ``VERSION``.
    """
    if isinstance(data, bytes):
        text = data.decode("utf-8", "surrogateescape")
    elif isinstance(data, str):
        text = data
    else:
        raise TypeError("data must be a str or bytes")

    cards: list[VCard] = []
    properties: list[tuple[str, str]] | None = None
    for number, line in _unfold(text.removeprefix(_BOM)):
        if isinstance(data, bytes):
            try:
                line = line.encode("utf-8", "surrogateescape").decode("utf-8")
            except UnicodeError:
                raise ValueError(f"invalid UTF-8 at line {number}") from None
        if not line.strip():
            continue
        match = _CONTENT_LINE_RE.match(line)
        if match is None:
            raise ValueError(f"malformed content line at line {number}")
        name = match.group("name").upper()
        value = match.group("value")
        is_boundary = name in ("BEGIN", "END") and value.strip().upper() == "VCARD"

        if properties is None:
            if not (is_boundary and name == "BEGIN"):
                raise ValueError(f"content outside a vCard at line {number}")
            properties = []
        elif name in ("BEGIN", "END"):
            if not (is_boundary and name == "END"):
                raise ValueError(f"unexpected {name} at line {number}")
            cards.append(_build_card(properties, number))
            properties = None
        else:
            properties.append((name, value))

    if properties is not None:
        raise ValueError("unterminated vCard at end of input")
    return tuple(cards)
