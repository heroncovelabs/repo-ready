"""Parse INI text into ordered section/key/value records with line numbers.

:func:`parse_ini` returns one :class:`IniRecord` per ``key = value`` entry in the
order the entries appear in the text.  Each record keeps the 1-based line number
on which it was written, so callers can point back at the source.

Rules:

- ``[name]`` starts a section; the name is stripped and must not be empty.
- ``key = value`` or ``key: value`` (whichever separator comes first) adds a
  record to the current section.  Key and value are stripped of surrounding
  whitespace; the key must not be empty.
- Blank lines and lines whose first non-blank character is ``#`` or ``;`` are
  comments and produce no records.
- A key must appear after a section header.
- A key may appear only once per section name.  Repeating a section header
  reopens that section, so a key repeated across the two headers is a duplicate.
  Keys are compared case-sensitively after stripping.

Malformed input raises :class:`IniParseError` (a ``ValueError``) that names the
offending line number.  Only the Python standard library is used and the output
is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["IniParseError", "IniRecord", "parse_ini"]

_COMMENT_PREFIXES = ("#", ";")


class IniParseError(ValueError):
    """Raised when INI text is malformed; ``line`` is the 1-based line number."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class IniRecord:
    """One ``key = value`` entry with its section and 1-based source line."""

    section: str
    key: str
    value: str
    line: int


def parse_ini(text: str) -> list[IniRecord]:
    """Return the records in ``text`` in source order.

    Raises ``TypeError`` when ``text`` is not a string and :class:`IniParseError`
    for a malformed header, a key outside any section, an empty key, a line that
    is neither a header, comment, blank nor ``key = value``, or a key repeated
    within the same section.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    records: list[IniRecord] = []
    seen: dict[str, dict[str, int]] = {}
    section: str | None = None

    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith(_COMMENT_PREFIXES):
            continue
        if line.startswith("["):
            section = _parse_header(line, number)
            seen.setdefault(section, {})
            continue
        if section is None:
            raise IniParseError(number, "key/value entry before any section header")
        key, value = _parse_entry(line, number)
        keys = seen[section]
        if key in keys:
            raise IniParseError(
                number,
                f"duplicate key {key!r} in section {section!r} (first defined on line {keys[key]})",
            )
        keys[key] = number
        records.append(IniRecord(section=section, key=key, value=value, line=number))
    return records


def _parse_header(line: str, number: int) -> str:
    if not line.endswith("]"):
        raise IniParseError(number, "section header must end with ']'")
    name = line[1:-1].strip()
    if not name:
        raise IniParseError(number, "section name must not be empty")
    return name


def _parse_entry(line: str, number: int) -> tuple[str, str]:
    positions = [pos for pos in (line.find("="), line.find(":")) if pos >= 0]
    if not positions:
        raise IniParseError(number, "expected 'key = value' or a [section] header")
    separator = min(positions)
    key = line[:separator].strip()
    if not key:
        raise IniParseError(number, "key must not be empty")
    return key, line[separator + 1 :].strip()
