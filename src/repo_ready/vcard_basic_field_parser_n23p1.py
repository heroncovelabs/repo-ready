"""Extract FN, ORG, TEL and EMAIL fields from vCard 3.0 and 4.0 text.

Input is unfolded according to RFC 6350 section 3.2: a line break (CRLF or
LF) immediately followed by a space or horizontal tab is removed together
with that one whitespace character, so the content continues on the previous
line.  Each card must be delimited by ``BEGIN:VCARD`` and ``END:VCARD`` and
must declare a supported ``VERSION``.

Only the four tracked properties are returned; every other property (``NOTE``,
``ADR``, ``PHOTO`` ...) is skipped.  Property names are case-insensitive and
may carry a group prefix (``item1.TEL``); parameters (``;TYPE=work``) are
ignored.  Values are unescaped (``\\n``, ``\\,``, ``\\;``, ``\\\\``).

Within one card:

* ``full_name`` is the first non-empty ``FN`` value, or ``None``.
* ``organizations`` holds one entry per ``ORG`` property.  Its unescaped,
  non-empty ``;``-separated components are joined with ``", "``.
* ``telephones`` and ``emails`` hold every non-empty value in document order.

Empty and whitespace-only values are dropped.  Empty input yields no cards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SUPPORTED_VERSIONS = frozenset({"3.0", "4.0"})

_BEGIN = "BEGIN:VCARD"
_END = "END:VCARD"


@dataclass(frozen=True)
class VCardContact:
    """The tracked fields of one vCard."""

    version: str
    full_name: str | None
    organizations: tuple[str, ...]
    telephones: tuple[str, ...]
    emails: tuple[str, ...]


@dataclass
class _CardBuilder:
    """Mutable accumulator used while a card is being read."""

    version: str | None = None
    full_name: str | None = None
    organizations: list[str] = field(default_factory=list)
    telephones: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)


def unfold_lines(text: str) -> list[str]:
    """Return the logical lines of ``text`` after RFC 6350 unfolding.

    Each CRLF or LF followed by a space or tab is removed along with that
    whitespace character.  Blank lines are kept.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if the first line is a continuation line.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    logical: list[str] = []
    for number, line in enumerate(text.replace("\r\n", "\n").split("\n"), start=1):
        if line[:1] in (" ", "\t"):
            if not logical:
                raise ValueError(f"folded continuation at line {number} has no owner")
            logical[-1] += line[1:]
        else:
            logical.append(line)
    return logical


def _split_escaped(value: str, separator: str) -> list[str]:
    """Split ``value`` on unescaped ``separator``, keeping escapes in the parts."""
    parts: list[str] = []
    buffer: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            buffer.append(value[index : index + 2])
            index += 2
            continue
        if char == separator:
            parts.append("".join(buffer))
            buffer = []
        else:
            buffer.append(char)
        index += 1
    parts.append("".join(buffer))
    return parts


def _unescape(text: str) -> str:
    """Resolve vCard value escapes; ``\\n``/``\\N`` become newlines."""
    out: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            out.append("\n" if following in "nN" else following)
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _apply_property(card: _CardBuilder, line: str, number: int) -> None:
    """Record one tracked property from a logical line into ``card``."""
    name_part, separator, value = line.partition(":")
    if not separator:
        raise ValueError(f"property without ':' at line {number}")
    name = name_part.split(";", 1)[0]
    if "." in name:
        name = name.rsplit(".", 1)[-1]
    name = name.strip().upper()
    if not name:
        raise ValueError(f"empty property name at line {number}")

    if name == "VERSION":
        version = value.strip()
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"unsupported vCard version at line {number}")
        card.version = version
    elif name == "FN":
        full_name = _unescape(value).strip()
        if full_name and card.full_name is None:
            card.full_name = full_name
    elif name == "ORG":
        components = [
            _unescape(part).strip() for part in _split_escaped(value, ";")
        ]
        organization = ", ".join(part for part in components if part)
        if organization:
            card.organizations.append(organization)
    elif name == "TEL":
        telephone = _unescape(value).strip()
        if telephone:
            card.telephones.append(telephone)
    elif name == "EMAIL":
        email = _unescape(value).strip()
        if email:
            card.emails.append(email)


def _finish(card: _CardBuilder, number: int) -> VCardContact:
    """Freeze a completed card, checking that it declared a version."""
    if card.version is None:
        raise ValueError(f"vCard ending at line {number} has no VERSION")
    return VCardContact(
        version=card.version,
        full_name=card.full_name,
        organizations=tuple(card.organizations),
        telephones=tuple(card.telephones),
        emails=tuple(card.emails),
    )


def parse_vcard(text: str) -> tuple[VCardContact, ...]:
    """Parse every vCard in ``text`` into :class:`VCardContact` records.

    Cards are returned in document order.  Blank lines are ignored.  Empty or
    whitespace-only input yields an empty tuple.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: for unbalanced or nested BEGIN/END lines, properties
            outside a card, properties without ``:``, empty property names,
            a missing or unsupported ``VERSION``, or a folded line with no
            owner.  Messages name line numbers, never property values.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not text.strip():
        return ()

    cards: list[VCardContact] = []
    current: _CardBuilder | None = None
    for number, line in enumerate(unfold_lines(text), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        marker = stripped.upper()
        if marker == _BEGIN:
            if current is not None:
                raise ValueError(f"nested BEGIN:VCARD at line {number}")
            current = _CardBuilder()
        elif marker == _END:
            if current is None:
                raise ValueError(f"END:VCARD without BEGIN:VCARD at line {number}")
            cards.append(_finish(current, number))
            current = None
        elif current is None:
            raise ValueError(f"property outside BEGIN/END at line {number}")
        else:
            _apply_property(current, line, number)

    if current is not None:
        raise ValueError("BEGIN:VCARD without matching END:VCARD")
    return tuple(cards)
