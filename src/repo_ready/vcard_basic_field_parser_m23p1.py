"""Parse vCard 3.0/4.0 text, extracting FN, ORG, TEL and EMAIL properties.

Lines are unfolded per RFC 6350 section 3.2 (a CRLF/LF followed by a single
space or tab is removed).  Output is deterministic and in input order.
Malformed input raises :class:`VCardParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SUPPORTED_VERSIONS = frozenset({"3.0", "4.0"})

_NAME_RE = re.compile(r"[A-Za-z0-9-]+")


class VCardParseError(ValueError):
    """Raised when vCard input is malformed."""


@dataclass(frozen=True)
class VCardProperty:
    """A TEL or EMAIL value with its upper-cased TYPE parameter values."""

    value: str
    types: tuple[str, ...] = ()


@dataclass(frozen=True)
class VCard:
    version: str
    formatted_name: str
    organizations: tuple[tuple[str, ...], ...]
    telephones: tuple[VCardProperty, ...]
    emails: tuple[VCardProperty, ...]


def unfold_lines(text: str) -> list[str]:
    """Unfold ``text`` into logical lines; blank lines are dropped."""
    if not isinstance(text, str):
        raise VCardParseError("input must be a string")
    raw = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: list[str] = []
    for raw_line in raw:
        if raw_line[:1] in (" ", "\t"):
            if not lines:
                raise VCardParseError("folded line without a preceding line")
            lines[-1] += raw_line[1:]
        else:
            lines.append(raw_line)
    return [line for line in lines if line != ""]


def _split_unescaped(value: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            buf.append(value[i : i + 2])
            i += 2
            continue
        if ch == sep:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _unescape(value: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            nxt = value[i + 1]
            out.append("\n" if nxt in "nN" else nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_content_line(line: str) -> tuple[str, list[tuple[str, str]], str]:
    """Return (NAME, [(param, value)], raw value) for one logical line."""
    in_quote = False
    colon = -1
    for idx, ch in enumerate(line):
        if ch == '"':
            in_quote = not in_quote
        elif ch == ":" and not in_quote:
            colon = idx
            break
    if colon < 0:
        raise VCardParseError(f"missing ':' in line: {line!r}")
    head, value = line[:colon], line[colon + 1 :]
    pieces: list[str] = []
    buf: list[str] = []
    in_quote = False
    for ch in head:
        if ch == '"':
            in_quote = not in_quote
        if ch == ";" and not in_quote:
            pieces.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    pieces.append("".join(buf))
    name = pieces[0]
    if "." in name:
        group, _, name = name.partition(".")
        if not _NAME_RE.fullmatch(group):
            raise VCardParseError(f"invalid group in line: {line!r}")
    if not _NAME_RE.fullmatch(name):
        raise VCardParseError(f"invalid property name in line: {line!r}")
    params: list[tuple[str, str]] = []
    for piece in pieces[1:]:
        key, eq, val = piece.partition("=")
        if not eq or not _NAME_RE.fullmatch(key):
            raise VCardParseError(f"invalid parameter {piece!r} in line: {line!r}")
        params.append((key.upper(), val))
    return name.upper(), params, value


def _types(params: list[tuple[str, str]]) -> tuple[str, ...]:
    result: list[str] = []
    for key, val in params:
        if key != "TYPE":
            continue
        for item in _split_unescaped(val, ","):
            item = item.strip().strip('"').upper()
            if item and item not in result:
                result.append(item)
    return tuple(result)


def parse_vcards(text: str) -> tuple[VCard, ...]:
    """Parse every vCard in ``text``; at least one is required."""
    cards: list[VCard] = []
    current: list[tuple[str, list[tuple[str, str]], str]] | None = None
    for line in unfold_lines(text):
        name, params, value = _split_content_line(line)
        if name == "BEGIN":
            if value.upper() != "VCARD" or current is not None:
                raise VCardParseError("unexpected BEGIN")
            current = []
        elif name == "END":
            if value.upper() != "VCARD" or current is None:
                raise VCardParseError("unexpected END")
            cards.append(_build_card(current))
            current = None
        elif current is None:
            raise VCardParseError(f"property outside VCARD: {name}")
        else:
            current.append((name, params, value))
    if current is not None:
        raise VCardParseError("missing END:VCARD")
    if not cards:
        raise VCardParseError("no vCard found")
    return tuple(cards)


def parse_vcard(text: str) -> VCard:
    """Parse text containing exactly one vCard."""
    cards = parse_vcards(text)
    if len(cards) != 1:
        raise VCardParseError(f"expected exactly one vCard, found {len(cards)}")
    return cards[0]


def _build_card(props: list[tuple[str, list[tuple[str, str]], str]]) -> VCard:
    if not props or props[0][0] != "VERSION":
        raise VCardParseError("VERSION must be the first property")
    version = props[0][2].strip()
    if version not in SUPPORTED_VERSIONS:
        raise VCardParseError(f"unsupported VERSION: {version!r}")
    fn: str | None = None
    orgs: list[tuple[str, ...]] = []
    tels: list[VCardProperty] = []
    emails: list[VCardProperty] = []
    for name, params, value in props[1:]:
        if name == "VERSION":
            raise VCardParseError("duplicate VERSION")
        if name == "FN":
            if fn is not None:
                raise VCardParseError("duplicate FN")
            fn = _unescape(value)
        elif name == "ORG":
            orgs.append(tuple(_unescape(p) for p in _split_unescaped(value, ";")))
        elif name == "TEL":
            tels.append(VCardProperty(_unescape(value), _types(params)))
        elif name == "EMAIL":
            emails.append(VCardProperty(_unescape(value), _types(params)))
    if fn is None or fn.strip() == "":
        raise VCardParseError("missing FN")
    return VCard(version, fn, tuple(orgs), tuple(tels), tuple(emails))
