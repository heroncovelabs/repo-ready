"""Parse INI text into ordered section/key/value records with line numbers.

``parse_ini`` returns one :class:`IniEntry` per ``key = value`` line in
document order.  Every entry records the 1-based line where its key starts, so
later reports can point back at the source file.

Syntax accepted:

- blank lines and lines whose first non-blank character is ``#`` or ``;`` are
  skipped; comments are not part of the records;
- ``[name]`` opens a section; repeating a header continues that section, so
  duplicate keys are detected across the repeated headers too;
- ``key = value`` or ``key: value``; the first ``=`` or ``:`` on the line is the
  separator, keys and values are stripped of surrounding whitespace, and keys
  are case-sensitive;
- an indented line directly after an entry continues its value; continuation
  lines are stripped and joined with ``\\n``.

Invalid input raises :class:`IniParseError` (a :class:`ValueError`) carrying
the offending 1-based line number: a key before any section header, an empty
key or section name, a malformed section header, a line with no separator, an
indented line with no entry to continue, or a key that repeats within the same
section.  A leading byte-order mark is ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

_COMMENT_PREFIXES = ("#", ";")
_BOM = "\ufeff"


class IniParseError(ValueError):
    """Invalid INI input; ``line`` is the 1-based line that caused it."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class IniEntry:
    """One ``key = value`` record; ``line`` is where the key starts (1-based)."""

    section: str
    key: str
    value: str
    line: int


@dataclass
class _Pending:
    """Mutable entry under construction, so continuation lines can extend it."""

    section: str
    key: str
    value_lines: list[str]
    line: int


def parse_ini(text: str) -> tuple[IniEntry, ...]:
    """Return the key/value records of ``text`` in document order.

    Raises:
        TypeError: When ``text`` is not a ``str``.
        IniParseError: When the text is malformed or repeats a key within a
            section.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    lines = text.splitlines()
    if lines and lines[0].startswith(_BOM):
        lines[0] = lines[0][len(_BOM) :]

    entries: list[IniEntry] = []
    seen: dict[tuple[str, str], int] = {}
    section: str | None = None
    pending: _Pending | None = None

    def flush() -> None:
        nonlocal pending
        if pending is None:
            return
        key = (pending.section, pending.key)
        if key in seen:
            raise IniParseError(
                pending.line,
                f"duplicate key {pending.key!r} in section {pending.section!r} "
                f"(first defined at line {seen[key]})",
            )
        seen[key] = pending.line
        entries.append(
            IniEntry(
                section=pending.section,
                key=pending.key,
                value="\n".join(pending.value_lines),
                line=pending.line,
            )
        )
        pending = None

    for number, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith(_COMMENT_PREFIXES):
            continue

        if raw[0].isspace():
            if pending is None:
                raise IniParseError(number, "indented line does not continue a value")
            pending.value_lines.append(stripped)
            continue

        if stripped.startswith("["):
            flush()
            section = _parse_header(stripped, number)
            continue

        if section is None:
            raise IniParseError(number, f"key {stripped!r} appears before any section")

        flush()
        key, value = _split_pair(stripped, number)
        pending = _Pending(section=section, key=key, value_lines=[value], line=number)

    flush()
    return tuple(entries)


def _parse_header(stripped: str, number: int) -> str:
    if not stripped.endswith("]"):
        raise IniParseError(number, f"malformed section header {stripped!r}")
    name = stripped[1:-1].strip()
    if not name:
        raise IniParseError(number, "section name is empty")
    if "[" in name or "]" in name:
        raise IniParseError(number, f"malformed section header {stripped!r}")
    return name


def _split_pair(stripped: str, number: int) -> tuple[str, str]:
    positions = [index for index in (stripped.find("="), stripped.find(":")) if index >= 0]
    if not positions:
        raise IniParseError(number, f"expected 'key = value', got {stripped!r}")
    index = min(positions)
    key = stripped[:index].strip()
    if not key:
        raise IniParseError(number, "key is empty")
    return key, stripped[index + 1 :].strip()
