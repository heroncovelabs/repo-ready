"""Parse INI text into ordered section/key/value records with line numbers.

:func:`parse_ini` returns one :class:`IniEntry` per ``key = value`` (or
``key: value``) line, in document order.  Every entry records the 1-based line
number on which it appeared, so callers can point back into the source.

Comment lines (starting with ``#`` or ``;``) and blank lines produce no
entries; they are skipped but still counted when assigning line numbers.

Invalid input raises :class:`IniParseError` (a :class:`ValueError`) that names
the offending line.  The following are rejected:

* a key/value line that appears before any ``[section]`` header;
* a section header that is not closed by ``]`` or has an empty name;
* a line that has no ``=`` or ``:`` separator, or an empty key;
* a key that already appeared earlier in the same section.

Keys and section names are matched exactly after whitespace is stripped; they
are not case-folded.  Values are stripped of surrounding whitespace and are
otherwise kept verbatim (no inline-comment or quote processing).
"""

from __future__ import annotations

from dataclasses import dataclass

_COMMENT_PREFIXES = ("#", ";")


class IniParseError(ValueError):
    """Raised when INI text cannot be parsed; the message names the line."""


@dataclass(frozen=True)
class IniEntry:
    """A single ``key = value`` record and where it was found.

    ``line`` is the 1-based line number of the record in the source text.
    """

    section: str
    key: str
    value: str
    line: int


def _parse_section_header(stripped: str, line_no: int) -> str:
    if not stripped.endswith("]"):
        raise IniParseError(f"line {line_no}: section header is not closed")
    name = stripped[1:-1].strip()
    if not name:
        raise IniParseError(f"line {line_no}: section name is empty")
    return name


def _parse_key_value(stripped: str, line_no: int) -> tuple[str, str]:
    positions = [i for i in (stripped.find("="), stripped.find(":")) if i >= 0]
    if not positions:
        raise IniParseError(f"line {line_no}: expected 'key = value'")
    separator = min(positions)
    key = stripped[:separator].strip()
    if not key:
        raise IniParseError(f"line {line_no}: key is empty")
    return key, stripped[separator + 1 :].strip()


def parse_ini(text: str) -> tuple[IniEntry, ...]:
    """Parse INI ``text`` into key/value entries in document order.

    Raises :class:`TypeError` if ``text`` is not a :class:`str` and
    :class:`IniParseError` for malformed input or duplicate keys.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    entries: list[IniEntry] = []
    seen: dict[tuple[str, str], int] = {}
    section: str | None = None

    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith(_COMMENT_PREFIXES):
            continue

        if stripped.startswith("["):
            section = _parse_section_header(stripped, line_no)
            continue

        if section is None:
            raise IniParseError(
                f"line {line_no}: key/value pair appears before any section"
            )

        key, value = _parse_key_value(stripped, line_no)
        first_line = seen.get((section, key))
        if first_line is not None:
            raise IniParseError(
                f"line {line_no}: duplicate key {key!r} in section "
                f"{section!r} (first defined on line {first_line})"
            )
        seen[(section, key)] = line_no
        entries.append(IniEntry(section=section, key=key, value=value, line=line_no))

    return tuple(entries)
