"""Parse vCard 3.0/4.0 text, extracting FN, ORG, TEL and EMAIL properties.

Folded lines are unfolded per RFC 6350 section 3.2 (a line break followed by
one space or tab is removed).  Other properties are ignored; structural
problems raise :class:`VCardParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["VCardParseError", "VCardContact", "unfold_lines", "parse_vcards"]

_SUPPORTED_VERSIONS = frozenset({"3.0", "4.0"})
_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")


class VCardParseError(ValueError):
    """Raised when the vCard input is invalid."""


@dataclass(frozen=True)
class VCardContact:
    version: str
    formatted_names: tuple[str, ...]
    organizations: tuple[tuple[str, ...], ...]
    telephones: tuple[str, ...]
    emails: tuple[str, ...]


def unfold_lines(text: str) -> list[str]:
    """Split ``text`` into logical lines, undoing RFC 6350 folding."""
    if not isinstance(text, str):
        raise VCardParseError("input must be a string")
    if text.startswith("\ufeff"):
        text = text[1:]
    lines: list[str] = []
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if raw[:1] in (" ", "\t"):
            if not lines:
                raise VCardParseError("continuation line without a preceding line")
            lines[-1] += raw[1:]
        else:
            lines.append(raw)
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


def _split_line(line: str) -> tuple[str, str]:
    """Return (uppercase property name without group, value)."""
    in_quote = False
    for idx, ch in enumerate(line):
        if ch == '"':
            in_quote = not in_quote
        elif ch == ":" and not in_quote:
            head, value = line[:idx], line[idx + 1 :]
            break
    else:
        raise VCardParseError(f"malformed line (missing ':'): {line!r}")
    name = head.split(";", 1)[0]
    if "." in name:
        group, name = name.split(".", 1)
        if not _NAME_RE.match(group):
            raise VCardParseError(f"invalid group name in line: {line!r}")
    if not _NAME_RE.match(name):
        raise VCardParseError(f"invalid property name in line: {line!r}")
    return name.upper(), value


def parse_vcards(text: str) -> list[VCardContact]:
    """Parse every vCard in ``text`` and return contacts in input order."""
    lines = unfold_lines(text)
    if not lines:
        raise VCardParseError("no vCard found")
    contacts: list[VCardContact] = []
    current: dict[str, list] | None = None
    version: str | None = None
    for line in lines:
        name, value = _split_line(line)
        if current is None:
            if name != "BEGIN" or value.strip().upper() != "VCARD":
                raise VCardParseError(f"expected BEGIN:VCARD, got {line!r}")
            current = {"FN": [], "ORG": [], "TEL": [], "EMAIL": []}
            version = None
            continue
        if name == "BEGIN":
            raise VCardParseError("nested BEGIN inside vCard")
        if name == "END":
            if value.strip().upper() != "VCARD":
                raise VCardParseError(f"unexpected END value: {value!r}")
            if version is None:
                raise VCardParseError("vCard is missing VERSION")
            contacts.append(
                VCardContact(
                    version=version,
                    formatted_names=tuple(current["FN"]),
                    organizations=tuple(current["ORG"]),
                    telephones=tuple(current["TEL"]),
                    emails=tuple(current["EMAIL"]),
                )
            )
            current = None
            continue
        if name == "VERSION":
            if version is not None:
                raise VCardParseError("duplicate VERSION")
            version = value.strip()
            if version not in _SUPPORTED_VERSIONS:
                raise VCardParseError(f"unsupported vCard version: {version!r}")
            continue
        if version is None:
            raise VCardParseError("VERSION must follow BEGIN:VCARD")
        if name == "FN":
            current["FN"].append(_unescape(value))
        elif name == "ORG":
            current["ORG"].append(
                tuple(_unescape(p) for p in _split_unescaped(value, ";"))
            )
        elif name in ("TEL", "EMAIL"):
            current[name].append(_unescape(value))
    if current is not None:
        raise VCardParseError("missing END:VCARD")
    return contacts
