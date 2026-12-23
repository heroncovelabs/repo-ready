"""Parse INI text into ordered, comment-preserving section/key/value records.

Syntax
------
* Lines are split with :meth:`str.splitlines`, so ``\\n``, ``\\r\\n`` and
  ``\\r`` endings are all accepted.  Line numbers are 1-based.
* Blank (whitespace-only) lines are ignored.
* A comment is a line whose first non-whitespace character is ``#`` or ``;``.
  The contiguous block of comment lines directly above a key is attached to
  that key's record (stripped of surrounding whitespace, markers kept).  A
  blank line or a section header ends the block, so comments that are not
  directly above a key are not attached to any record.
* A section header is ``[name]``; ``name`` is stripped and must be non-empty
  and must not contain ``[`` or ``]``.  A section may be reopened later.
* An entry is ``key = value`` or ``key: value``, split on the first ``=`` or
  ``:``.  Key and value are stripped; the key must be non-empty.  Inline
  comment markers are not special, so the value is kept verbatim.
* Entries before the first section header belong to the global section ``""``.

Keys are case-sensitive.  A key repeated within the same section (including a
reopened section) raises :class:`IniParseError` pointing at the repeat, as does
any line that is neither blank, a comment, a header nor an entry.

Records are returned in source order; only the standard library is used and
the output is fully deterministic.
"""

from dataclasses import dataclass

__all__ = ["GLOBAL_SECTION", "IniEntry", "IniParseError", "parse_ini"]

GLOBAL_SECTION = ""

_COMMENT_PREFIXES = ("#", ";")


@dataclass(frozen=True)
class IniEntry:
    """A single key/value pair with its section, line number and comments."""

    section: str
    key: str
    value: str
    line: int
    comments: tuple[str, ...] = ()


class IniParseError(ValueError):
    """Raised when INI text is malformed; ``line`` is the 1-based line number."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


def _parse_section_name(stripped: str, line: int) -> str:
    if not stripped.endswith("]"):
        raise IniParseError(line, f"unterminated section header {stripped!r}")
    name = stripped[1:-1].strip()
    if not name:
        raise IniParseError(line, "empty section name")
    if "[" in name or "]" in name:
        raise IniParseError(line, f"invalid section name {name!r}")
    return name


def _split_entry(stripped: str, line: int) -> tuple[str, str]:
    positions = [pos for pos in (stripped.find("="), stripped.find(":")) if pos >= 0]
    if not positions:
        raise IniParseError(line, f"expected 'key = value', got {stripped!r}")
    split_at = min(positions)
    key = stripped[:split_at].strip()
    if not key:
        raise IniParseError(line, "empty key")
    return key, stripped[split_at + 1 :].strip()


def parse_ini(text: str) -> list[IniEntry]:
    """Parse ``text`` into :class:`IniEntry` records in source order.

    Raises :class:`TypeError` if ``text`` is not a ``str`` and
    :class:`IniParseError` for malformed lines or duplicate keys.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    entries: list[IniEntry] = []
    seen: dict[tuple[str, str], int] = {}
    section = GLOBAL_SECTION
    pending_comments: list[str] = []

    for line, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            pending_comments.clear()
        elif stripped.startswith(_COMMENT_PREFIXES):
            pending_comments.append(stripped)
        elif stripped.startswith("["):
            section = _parse_section_name(stripped, line)
            pending_comments.clear()
        else:
            key, value = _split_entry(stripped, line)
            first_line = seen.get((section, key))
            if first_line is not None:
                raise IniParseError(
                    line,
                    f"duplicate key {key!r} in section {section!r} "
                    f"(first defined on line {first_line})",
                )
            seen[(section, key)] = line
            entries.append(IniEntry(section, key, value, line, tuple(pending_comments)))
            pending_comments.clear()

    return entries
