"""Parse INI text into ordered section/key/value records with line numbers."""

from __future__ import annotations

from dataclasses import dataclass


class IniParseError(ValueError):
    """Raised when INI text is malformed."""


@dataclass(frozen=True)
class IniRecord:
    section: str
    key: str
    value: str
    line: int


def parse_ini(text: str) -> tuple[IniRecord, ...]:
    """Parse ``text`` into records in source order.

    Blank lines and lines starting with ``#`` or ``;`` are comments and are
    skipped (line numbers still count them). Keys before any section header
    belong to section ``""``. Duplicate keys within a section raise
    IniParseError, even if the section header is repeated.
    """
    if not isinstance(text, str):
        raise IniParseError("text must be a str")
    records: list[IniRecord] = []
    seen: dict[str, set[str]] = {}
    section = ""
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line[0] == "[":
            if not line.endswith("]"):
                raise IniParseError(f"line {lineno}: unterminated section header")
            name = line[1:-1].strip()
            if not name or "[" in name or "]" in name:
                raise IniParseError(f"line {lineno}: invalid section name")
            section = name
            seen.setdefault(section, set())
            continue
        sep = line.find("=")
        if sep < 0:
            raise IniParseError(f"line {lineno}: expected 'key = value'")
        key = line[:sep].strip()
        if not key:
            raise IniParseError(f"line {lineno}: empty key")
        keys = seen.setdefault(section, set())
        if key in keys:
            raise IniParseError(
                f"line {lineno}: duplicate key {key!r} in section {section!r}"
            )
        keys.add(key)
        records.append(IniRecord(section, key, line[sep + 1 :].strip(), lineno))
    return tuple(records)
