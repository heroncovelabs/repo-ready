"""Parse the FN, ORG, TEL and EMAIL fields of vCard 3.0 and 4.0 data.

Input is unfolded according to RFC 6350 section 3.2: a line break followed by
a single space or horizontal tab is removed, and the remainder of the line is
appended to the previous logical line.  CRLF, LF and bare CR line endings are
all accepted.

Each ``BEGIN:VCARD`` / ``END:VCARD`` block yields one :class:`VCard`.  Property
groups (``item1.TEL``), parameters (``TEL;TYPE=work``) and properties other
than the four supported fields are accepted and ignored.  Text values are
unescaped (``\\n``, ``\\,``, ``\\;``, ``\\\\``).

Malformed input raises :class:`VCardError`.  Error messages never echo the
input, so contact details such as phone numbers or e-mail addresses do not leak
into logs.
"""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_VERSIONS = frozenset({"3.0", "4.0"})

_ESCAPES = {"\\": "\\", ",": ",", ";": ";", "n": "\n", "N": "\n"}


class VCardError(ValueError):
    """Raised when vCard input is malformed or uses an unsupported version."""


@dataclass(frozen=True)
class VCard:
    """The basic fields of one vCard.

    ``fn`` and ``org`` are ``None`` when absent or empty.  ``org`` is the
    organization name, i.e. the first component of the structured ORG value.
    ``tel`` and ``email`` hold every non-empty value in source order.
    """

    fn: str | None = None
    org: str | None = None
    tel: tuple[str, ...] = ()
    email: tuple[str, ...] = ()


def unfold_lines(text: str) -> list[str]:
    """Return the logical content lines of ``text`` after RFC 6350 unfolding.

    Blank lines are dropped.  Raises :class:`TypeError` for non-string input and
    :class:`VCardError` when the first line is a continuation line.
    """
    if not isinstance(text, str):
        raise TypeError(f"vCard text must be str, not {type(text).__name__}")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    logical: list[str] = []
    for raw in normalized.split("\n"):
        if raw[:1] in (" ", "\t"):
            if not logical:
                raise VCardError("folded line has no preceding line")
            logical[-1] += raw[1:]
        else:
            logical.append(raw)
    return [line for line in logical if line.strip()]


def parse_vcard(text: str) -> VCard:
    """Parse ``text`` holding exactly one vCard and return its basic fields.

    Raises :class:`VCardError` if the text contains zero or several vCards.
    """
    cards = parse_vcards(text)
    if len(cards) != 1:
        raise VCardError(f"expected exactly one vCard, found {len(cards)}")
    return cards[0]


def parse_vcards(text: str) -> list[VCard]:
    """Parse every ``BEGIN:VCARD`` block in ``text`` in source order.

    Returns an empty list when ``text`` holds no vCard.  Raises
    :class:`VCardError` for content outside a block, nested or unmatched
    BEGIN/END lines, a missing END, or an unsupported VERSION.
    """
    cards: list[VCard] = []
    block: list[tuple[str, str]] | None = None
    for line in unfold_lines(text):
        head, value = _split_property(line)
        name = _property_name(head)
        if block is None:
            if name != "BEGIN" or value.strip().upper() != "VCARD":
                raise VCardError("content found outside BEGIN:VCARD/END:VCARD")
            block = []
        elif name == "BEGIN":
            raise VCardError("nested BEGIN:VCARD is not allowed")
        elif name == "END":
            if value.strip().upper() != "VCARD":
                raise VCardError("END does not match BEGIN:VCARD")
            cards.append(_build_card(block))
            block = None
        else:
            block.append((name, value))
    if block is not None:
        raise VCardError("missing END:VCARD")
    return cards


def _split_property(line: str) -> tuple[str, str]:
    """Split a content line into its name-and-parameters part and its value.

    The separator is the first ``:`` outside a double-quoted parameter value.
    """
    in_quotes = False
    for index, char in enumerate(line):
        if char == '"':
            in_quotes = not in_quotes
        elif char == ":" and not in_quotes:
            return line[:index], line[index + 1 :]
    raise VCardError("property line has no ':' separator")


def _property_name(head: str) -> str:
    """Return the upper-cased property name, without group or parameters."""
    name = head.split(";", 1)[0]
    if "." in name:
        name = name.rsplit(".", 1)[1]
    name = name.strip().upper()
    if not name:
        raise VCardError("property has an empty name")
    return name


def _unescape(value: str) -> str:
    """Decode the RFC 6350 text escapes in ``value``."""
    out: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value) and value[index + 1] in _ESCAPES:
            out.append(_ESCAPES[value[index + 1]])
            index += 2
        else:
            out.append(char)
            index += 1
    return "".join(out)


def _split_components(value: str) -> list[str]:
    """Split a structured value on ``;`` that is not escaped by a backslash."""
    parts: list[str] = []
    current: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            current.append(value[index : index + 2])
            index += 2
            continue
        if char == ";":
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
        index += 1
    parts.append("".join(current))
    return parts


def _build_card(block: list[tuple[str, str]]) -> VCard:
    """Collect the supported fields from the properties of one vCard block."""
    fn: str | None = None
    org: str | None = None
    tel: list[str] = []
    email: list[str] = []
    for name, raw in block:
        if name == "VERSION":
            version = raw.strip()
            if version not in SUPPORTED_VERSIONS:
                raise VCardError(f"unsupported vCard version: {version!r}")
        elif name == "FN":
            value = _unescape(raw).strip()
            if fn is None and value:
                fn = value
        elif name == "ORG":
            value = _unescape(_split_components(raw)[0]).strip()
            if org is None and value:
                org = value
        elif name == "TEL":
            value = _unescape(raw).strip()
            if value:
                tel.append(value)
        elif name == "EMAIL":
            value = _unescape(raw).strip()
            if value:
                email.append(value)
    return VCard(fn=fn, org=org, tel=tuple(tel), email=tuple(email))
