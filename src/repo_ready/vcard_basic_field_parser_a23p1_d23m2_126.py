"""Parse vCard 3.0 / 4.0 text and extract FN, ORG, TEL and EMAIL properties.

Content lines are unfolded as described in RFC 6350 section 3.2: a physical
line that starts with a space or horizontal tab continues the previous logical
line, and that single leading whitespace character is removed.  Line endings
may be CRLF, LF or CR.  Blank lines are ignored.

Each ``BEGIN:VCARD`` ... ``END:VCARD`` block yields one :class:`VCard`:

* ``fn``    - the FN values, in document order (text, unescaped).
* ``org``   - one tuple per ORG property; each tuple holds the ``;``-separated
  components, unescaped and stripped.
* ``tel``   - the TEL values, stripped, in document order.
* ``email`` - the EMAIL values, stripped, in document order.

Property parameters and group prefixes are accepted and ignored.  Any
malformed input raises :class:`VCardError`; the messages never echo property
values, so personal data does not leak into logs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SUPPORTED_VERSIONS = frozenset({"3.0", "4.0"})
TRACKED_PROPERTIES = frozenset({"FN", "ORG", "TEL", "EMAIL"})

_LINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")
_NAME_RE = re.compile(r"[A-Z0-9-]+")


class VCardError(ValueError):
    """Raised for malformed, empty or unsupported vCard input."""


@dataclass(frozen=True)
class VCard:
    """The tracked properties of one vCard block."""

    fn: tuple[str, ...] = ()
    org: tuple[tuple[str, ...], ...] = ()
    tel: tuple[str, ...] = ()
    email: tuple[str, ...] = ()


def unfold_lines(text: str) -> list[str]:
    """Return the logical content lines of ``text`` after RFC 6350 unfolding.

    Raises:
        TypeError: if ``text`` is not a ``str``.
        VCardError: if the first content line is a continuation line.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    logical: list[str] = []
    for raw in _LINE_SPLIT_RE.split(text):
        if raw[:1] in (" ", "\t"):
            if not logical:
                raise VCardError("continuation line before any content line")
            logical[-1] += raw[1:]
        elif raw.strip() == "":
            continue
        else:
            logical.append(raw)
    return logical


def _split_property(line: str) -> tuple[str, str]:
    """Split a logical line into its upper-case property name and raw value.

    Parameters are discarded and any group prefix (``item1.TEL``) is removed.
    The separating colon is the first one outside a double-quoted parameter.
    """
    in_quote = False
    colon = -1
    for index, char in enumerate(line):
        if char == '"':
            in_quote = not in_quote
        elif char == ":" and not in_quote:
            colon = index
            break
    if colon < 0:
        raise VCardError("property line has no ':' separator")
    head = line[:colon]
    value = line[colon + 1 :]
    name = head.split(";", 1)[0]
    if "." in name:
        name = name.rsplit(".", 1)[1]
    name = name.strip().upper()
    if not _NAME_RE.fullmatch(name):
        raise VCardError("invalid property name")
    return name, value


def _unescape(value: str) -> str:
    """Undo RFC 6350 text escapes (``\\\\``, ``\\,``, ``\\;``, ``\\n``)."""
    out: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            following = value[index + 1]
            if following in "nN":
                out.append("\n")
            elif following in ",;\\":
                out.append(following)
            else:
                out.append(char + following)
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _split_components(value: str) -> list[str]:
    """Split on unescaped ``;`` and unescape each component."""
    parts: list[str] = []
    buffer: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            buffer.append(value[index : index + 2])
            index += 2
            continue
        if char == ";":
            parts.append("".join(buffer))
            buffer = []
        else:
            buffer.append(char)
        index += 1
    parts.append("".join(buffer))
    return [_unescape(part) for part in parts]


def _build_card(props: dict[str, list[str]]) -> VCard:
    """Turn the collected raw property values of one card into a :class:`VCard`."""
    versions = props.get("VERSION", [])
    if versions:
        version = versions[0].strip()
        if version not in SUPPORTED_VERSIONS:
            raise VCardError(f"unsupported vCard version: {version!r}")

    fn: list[str] = []
    for value in props.get("FN", []):
        stripped = value.strip()
        if not stripped:
            raise VCardError("empty FN value")
        fn.append(_unescape(stripped))

    org: list[tuple[str, ...]] = []
    for value in props.get("ORG", []):
        stripped = value.strip()
        if not stripped:
            raise VCardError("empty ORG value")
        components = tuple(part.strip() for part in _split_components(stripped))
        if not any(components):
            raise VCardError("empty ORG value")
        org.append(components)

    tel = _plain_values(props, "TEL")
    email = _plain_values(props, "EMAIL")
    return VCard(fn=tuple(fn), org=tuple(org), tel=tel, email=email)


def _plain_values(props: dict[str, list[str]], name: str) -> tuple[str, ...]:
    values: list[str] = []
    for value in props.get(name, []):
        stripped = value.strip()
        if not stripped:
            raise VCardError(f"empty {name} value")
        values.append(stripped)
    return tuple(values)


def parse_vcards(text: str) -> tuple[VCard, ...]:
    """Parse every vCard block in ``text``.

    Raises:
        TypeError: if ``text`` is not a ``str``.
        VCardError: if ``text`` is empty or blank, contains no vCard, has
            content outside a block, has nested or unterminated blocks,
            declares an unsupported VERSION, or has an empty tracked value.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not text.strip():
        raise VCardError("input is empty")

    cards: list[VCard] = []
    current: dict[str, list[str]] | None = None
    for line in unfold_lines(text):
        name, value = _split_property(line)
        if current is None:
            if name == "BEGIN" and value.strip().upper() == "VCARD":
                current = {}
                continue
            raise VCardError("content outside BEGIN:VCARD/END:VCARD")
        if name == "BEGIN":
            raise VCardError("nested BEGIN:VCARD is not allowed")
        if name == "END":
            if value.strip().upper() != "VCARD":
                raise VCardError("END does not match BEGIN:VCARD")
            cards.append(_build_card(current))
            current = None
            continue
        if name == "VERSION" or name in TRACKED_PROPERTIES:
            current.setdefault(name, []).append(value)

    if current is not None:
        raise VCardError("missing END:VCARD")
    if not cards:
        raise VCardError("no vCard block found")
    return tuple(cards)
