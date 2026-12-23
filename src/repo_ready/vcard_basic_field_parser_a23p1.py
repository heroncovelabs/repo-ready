"""Extract FN, ORG, TEL and EMAIL from vCard 3.0 and 4.0 text.

:func:`parse_vcards` unfolds content lines as described in RFC 6350 section
3.2 (a CRLF, LF or CR followed by a single space or horizontal tab continues
the previous line), then reads every ``BEGIN:VCARD`` / ``END:VCARD`` block and
returns one :class:`VCardContact` per card, in input order.

Only the four properties named above are kept.  Property parameters and all
other properties are ignored.  Values are unescaped (``\\n``, ``\\,``, ``\\;``
and ``\\\\``), and the structured ``ORG`` value is split on unescaped
semicolons.

Invalid input raises :class:`VCardParseError`; the parser never guesses.  The
parser is pure and deterministic: the same text always gives the same result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SUPPORTED_VERSIONS = frozenset({"3.0", "4.0"})

_NAME_RE = re.compile(r"[A-Za-z0-9-]+")
_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+")
_ESCAPABLE = frozenset({",", ";", "\\"})
_NEWLINE_ESCAPES = frozenset({"n", "N"})


class VCardParseError(ValueError):
    """Raised when vCard text is malformed or contains an invalid value."""


@dataclass(frozen=True)
class VCardContact:
    """The FN, ORG, TEL and EMAIL values of one vCard.

    ``full_name`` is ``None`` when the card has no FN property.
    ``organization`` holds the non-empty components of the ORG value, so
    ``ORG:Acme;Sales`` gives ``("Acme", "Sales")``.  ``telephones`` and
    ``emails`` keep the order in which the properties appear.
    """

    full_name: str | None = None
    organization: tuple[str, ...] = ()
    telephones: tuple[str, ...] = ()
    emails: tuple[str, ...] = ()


def unfold_lines(text: str) -> list[str]:
    """Return the logical content lines of ``text`` with RFC 6350 unfolding.

    Line endings may be CRLF, LF or CR.  A line that starts with a space or a
    horizontal tab is appended to the previous line with that one leading
    whitespace character removed.  A continuation line with no preceding
    content line raises :class:`VCardParseError`.
    """
    if not isinstance(text, str):
        raise TypeError("vCard text must be str")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for raw in normalized.split("\n"):
        if raw[:1] in (" ", "\t"):
            if not lines:
                raise VCardParseError("continuation line before any content line")
            lines[-1] += raw[1:]
        else:
            lines.append(raw)
    return lines


def parse_vcards(text: str) -> tuple[VCardContact, ...]:
    """Parse every vCard in ``text`` and return them in input order.

    Blank lines between cards are ignored.  Raises :class:`VCardParseError`
    for content outside a card, a nested or unterminated card, an unsupported
    ``VERSION``, a missing ``:`` or an invalid property name, an empty FN,
    TEL or EMAIL value, or an EMAIL value without ``@``.
    """
    contacts: list[VCardContact] = []
    current: list[tuple[str, str]] | None = None

    for line in unfold_lines(text):
        if not line.strip():
            continue
        name, value = _split_property(line)

        if name == "BEGIN":
            if value.strip().upper() != "VCARD":
                raise VCardParseError(f"unsupported BEGIN value: {value!r}")
            if current is not None:
                raise VCardParseError("nested BEGIN:VCARD")
            current = []
        elif name == "END":
            if value.strip().upper() != "VCARD":
                raise VCardParseError(f"unsupported END value: {value!r}")
            if current is None:
                raise VCardParseError("END:VCARD without BEGIN:VCARD")
            contacts.append(_build_contact(current))
            current = None
        elif current is None:
            raise VCardParseError(f"property {name} outside BEGIN:VCARD")
        else:
            current.append((name, value))

    if current is not None:
        raise VCardParseError("unterminated vCard: missing END:VCARD")
    return tuple(contacts)


def _find_value_colon(line: str) -> int:
    """Return the index of the ``:`` that ends the name and parameters.

    Colons inside double-quoted parameter values are skipped.
    """
    in_quotes = False
    for index, char in enumerate(line):
        if char == '"':
            in_quotes = not in_quotes
        elif char == ":" and not in_quotes:
            return index
    return -1


def _split_property(line: str) -> tuple[str, str]:
    """Split one content line into its upper-case property name and raw value.

    Any ``group.`` prefix and any ``;PARAM=...`` parameters are dropped.
    """
    colon = _find_value_colon(line)
    if colon < 0:
        raise VCardParseError(f"content line has no ':': {line!r}")
    head = line[:colon].split(";", 1)[0]
    name = head.rpartition(".")[2]
    if not _NAME_RE.fullmatch(name):
        raise VCardParseError(f"invalid property name: {name!r}")
    return name.upper(), line[colon + 1 :]


def _unescape(value: str) -> str:
    """Undo vCard text escaping.  Unknown escapes are kept verbatim."""
    out: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            following = value[index + 1]
            if following in _NEWLINE_ESCAPES:
                out.append("\n")
            elif following in _ESCAPABLE:
                out.append(following)
            else:
                out.append(char)
                out.append(following)
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _split_structured(value: str) -> list[str]:
    """Split a structured value on semicolons that are not escaped."""
    parts: list[str] = []
    buffer: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            buffer.append(char)
            buffer.append(value[index + 1])
            index += 2
            continue
        if char == ";":
            parts.append("".join(buffer))
            buffer = []
        else:
            buffer.append(char)
        index += 1
    parts.append("".join(buffer))
    return parts


def _build_contact(properties: list[tuple[str, str]]) -> VCardContact:
    """Build a :class:`VCardContact` from the properties of one card."""
    full_name: str | None = None
    organization: tuple[str, ...] = ()
    telephones: list[str] = []
    emails: list[str] = []

    for name, value in properties:
        if name == "VERSION":
            version = value.strip()
            if version not in SUPPORTED_VERSIONS:
                raise VCardParseError(f"unsupported vCard VERSION: {version!r}")
        elif name == "FN" and full_name is None:
            full_name = _required_text(name, value)
        elif name == "ORG" and not organization:
            components = (_unescape(part).strip() for part in _split_structured(value))
            organization = tuple(part for part in components if part)
        elif name == "TEL":
            telephones.append(_required_text(name, value))
        elif name == "EMAIL":
            email = _required_text(name, value)
            if not _EMAIL_RE.fullmatch(email):
                raise VCardParseError(f"invalid EMAIL value: {email!r}")
            emails.append(email)

    return VCardContact(
        full_name=full_name,
        organization=organization,
        telephones=tuple(telephones),
        emails=tuple(emails),
    )


def _required_text(name: str, value: str) -> str:
    """Unescape and strip a text value, rejecting an empty result."""
    text = _unescape(value).strip()
    if not text:
        raise VCardParseError(f"empty {name} value")
    return text
