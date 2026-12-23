"""Parse vCard 3.0/4.0 text, extracting FN, ORG, TEL and EMAIL (RFC 6350 unfolding)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SUPPORTED_VERSIONS = ("3.0", "4.0")
_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")


class VCardParseError(ValueError):
    """Raised when vCard input is malformed."""


@dataclass(frozen=True)
class VCardField:
    value: str
    params: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class VCard:
    version: str
    fn: tuple[str, ...] = ()
    org: tuple[tuple[str, ...], ...] = ()
    tel: tuple[VCardField, ...] = field(default_factory=tuple)
    email: tuple[VCardField, ...] = field(default_factory=tuple)


def unfold(text: str) -> list[str]:
    """Unfold content lines: a line break followed by one space/tab continues the line."""
    if not isinstance(text, str):
        raise VCardParseError("input must be a string")
    raw = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: list[str] = []
    for line in raw:
        if line[:1] in (" ", "\t"):
            if not lines:
                raise VCardParseError("continuation line without a preceding line")
            lines[-1] += line[1:]
        else:
            lines.append(line)
    return [ln for ln in lines if ln != ""]


def _split_unescaped(value: str, sep: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            cur.append(value[i : i + 2])
            i += 2
            continue
        if ch == sep:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    parts.append("".join(cur))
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


def _split_line(line: str) -> tuple[str, list[tuple[str, str]], str]:
    """Split into (NAME, params, raw value); colon inside quotes is not a separator."""
    in_q = False
    colon = -1
    for i, ch in enumerate(line):
        if ch == '"':
            in_q = not in_q
        elif ch == ":" and not in_q:
            colon = i
            break
    if colon < 0:
        raise VCardParseError(f"missing ':' in line: {line!r}")
    head, value = line[:colon], line[colon + 1 :]
    pieces: list[str] = []
    cur: list[str] = []
    in_q = False
    for ch in head:
        if ch == '"':
            in_q = not in_q
        if ch == ";" and not in_q:
            pieces.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    pieces.append("".join(cur))
    name = pieces[0]
    if "." in name:
        group, _, name = name.partition(".")
        if not _NAME_RE.match(group):
            raise VCardParseError(f"invalid group in line: {line!r}")
    if not name or not _NAME_RE.match(name):
        raise VCardParseError(f"invalid property name in line: {line!r}")
    params: list[tuple[str, str]] = []
    for p in pieces[1:]:
        key, eq, val = p.partition("=")
        if not eq or not _NAME_RE.match(key):
            raise VCardParseError(f"invalid parameter {p!r} in line: {line!r}")
        if val.count('"') not in (0, 2):
            raise VCardParseError(f"unbalanced quote in line: {line!r}")
        params.append((key.upper(), val.replace('"', "")))
    if in_q:
        raise VCardParseError(f"unbalanced quote in line: {line!r}")
    return name.upper(), params, value


def parse_vcards(text: str) -> list[VCard]:
    """Parse all vCards in ``text``; raise VCardParseError on malformed input."""
    lines = unfold(text)
    if not lines:
        raise VCardParseError("no vCard found")
    cards: list[VCard] = []
    current: dict | None = None
    for line in lines:
        name, params, raw = _split_line(line)
        if name == "BEGIN":
            if current is not None:
                raise VCardParseError("nested BEGIN:VCARD")
            if raw.strip().upper() != "VCARD":
                raise VCardParseError(f"unsupported BEGIN: {raw!r}")
            current = {"version": None, "fn": [], "org": [], "tel": [], "email": []}
            continue
        if current is None:
            raise VCardParseError("content outside BEGIN:VCARD/END:VCARD")
        if name == "END":
            if raw.strip().upper() != "VCARD":
                raise VCardParseError(f"unsupported END: {raw!r}")
            if current["version"] is None:
                raise VCardParseError("missing VERSION")
            if not current["fn"]:
                raise VCardParseError("missing FN")
            cards.append(
                VCard(
                    current["version"],
                    tuple(current["fn"]),
                    tuple(current["org"]),
                    tuple(current["tel"]),
                    tuple(current["email"]),
                )
            )
            current = None
        elif name == "VERSION":
            if raw not in SUPPORTED_VERSIONS:
                raise VCardParseError(f"unsupported VERSION: {raw!r}")
            if current["version"] is not None:
                raise VCardParseError("duplicate VERSION")
            current["version"] = raw
        elif name == "FN":
            current["fn"].append(_unescape(raw))
        elif name == "ORG":
            current["org"].append(tuple(_unescape(p) for p in _split_unescaped(raw, ";")))
        elif name in ("TEL", "EMAIL"):
            current[name.lower()].append(VCardField(_unescape(raw), tuple(params)))
    if current is not None:
        raise VCardParseError("missing END:VCARD")
    if not cards:
        raise VCardParseError("no vCard found")
    return cards


def parse_vcard(text: str) -> VCard:
    """Parse exactly one vCard."""
    cards = parse_vcards(text)
    if len(cards) != 1:
        raise VCardParseError(f"expected exactly one vCard, found {len(cards)}")
    return cards[0]
