"""Parse ``/etc/hosts`` style files into address/hostname entries.

A hosts file maps IP addresses to hostnames, one entry per line::

    127.0.0.1   localhost localhost.localdomain
    ::1         localhost ip6-localhost
    # comments and blank lines are ignored

:func:`parse_hosts_text` turns such text into a deterministic tuple of
:class:`HostsEntry` objects.  Comments (``#`` starts a comment, even mid-line)
and blank lines are ignored.  Lines whose first field is not a valid IPv4 or
IPv6 address are *flagged*: they are reported in
:attr:`HostsParseResult.invalid` as :class:`InvalidHostsLine` records and never
appear in :attr:`HostsParseResult.entries`.  Lines with a valid address but no
hostname are flagged the same way.

The parser is pure, deterministic and never raises for malformed input; only
programming errors (non-string input) raise :class:`HostsParseError`.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "HostsEntry",
    "HostsParseError",
    "HostsParseResult",
    "InvalidHostsLine",
    "format_entry",
    "parse_hosts_file",
    "parse_hosts_line",
    "parse_hosts_text",
]

_COMMENT = "#"


class HostsParseError(ValueError):
    """Raised for invalid parser arguments (not for malformed file content)."""


@dataclass(frozen=True, order=True)
class HostsEntry:
    """One valid hosts line: an address plus one or more hostnames.

    ``address`` is the canonical string form of the parsed address (so
    ``::0:1`` becomes ``::1`` and ``127.000.000.001`` is rejected as invalid
    by :mod:`ipaddress`).  ``hostnames`` keeps the file order and duplicates.
    """

    address: str
    hostnames: tuple[str, ...]
    line_number: int = 0

    @property
    def version(self) -> int:
        """IP version of :attr:`address` (``4`` or ``6``)."""
        return ipaddress.ip_address(self.address).version

    @property
    def is_ipv4(self) -> bool:
        return self.version == 4

    @property
    def is_ipv6(self) -> bool:
        return self.version == 6


@dataclass(frozen=True, order=True)
class InvalidHostsLine:
    """A line that could not be parsed, with the reason it was flagged."""

    line_number: int
    text: str
    reason: str


@dataclass(frozen=True)
class HostsParseResult:
    """Outcome of parsing a hosts file.

    ``entries`` holds the valid mappings in file order, ``invalid`` the flagged
    lines in file order, and ``ignored`` the number of blank/comment-only
    lines that were skipped.
    """

    entries: tuple[HostsEntry, ...] = ()
    invalid: tuple[InvalidHostsLine, ...] = ()
    ignored: int = 0

    @property
    def ok(self) -> bool:
        """``True`` when no line was flagged as invalid."""
        return not self.invalid

    @property
    def hostnames(self) -> tuple[str, ...]:
        """All hostnames from valid entries, in file order."""
        return tuple(name for entry in self.entries for name in entry.hostnames)

    def lookup(self, hostname: str) -> tuple[str, ...]:
        """Return the addresses mapped to ``hostname``, in file order."""
        return tuple(
            entry.address
            for entry in self.entries
            if hostname in entry.hostnames
        )

    def to_mapping(self) -> dict[str, tuple[str, ...]]:
        """Return ``{hostname: (address, ...)}`` with sorted hostname keys."""
        mapping: dict[str, list[str]] = {}
        for entry in self.entries:
            for name in entry.hostnames:
                mapping.setdefault(name, []).append(entry.address)
        return {name: tuple(mapping[name]) for name in sorted(mapping)}


def _strip_comment(line: str) -> str:
    index = line.find(_COMMENT)
    return line if index < 0 else line[:index]


def _parse_address(token: str) -> str | None:
    try:
        return str(ipaddress.ip_address(token))
    except ValueError:
        return None


def parse_hosts_line(line: str, line_number: int = 0) -> HostsEntry | InvalidHostsLine | None:
    """Parse a single hosts line.

    Returns a :class:`HostsEntry` for a valid mapping, an
    :class:`InvalidHostsLine` when the line is flagged, and ``None`` when the
    line is blank or comment-only (i.e. ignored).
    """
    if not isinstance(line, str):
        raise HostsParseError(f"line must be a string, got {type(line).__name__}")
    if not isinstance(line_number, int) or isinstance(line_number, bool):
        raise HostsParseError("line_number must be an int")
    text = line.rstrip("\r\n")
    content = _strip_comment(text).strip()
    if not content:
        return None
    fields = content.split()
    address = _parse_address(fields[0])
    if address is None:
        return InvalidHostsLine(
            line_number=line_number,
            text=text.strip(),
            reason=f"invalid IP address: {fields[0]!r}",
        )
    hostnames = tuple(fields[1:])
    if not hostnames:
        return InvalidHostsLine(
            line_number=line_number,
            text=text.strip(),
            reason="missing hostname",
        )
    return HostsEntry(address=address, hostnames=hostnames, line_number=line_number)


def parse_hosts_text(text: str, *, start_line: int = 1) -> HostsParseResult:
    """Parse hosts file ``text`` into a :class:`HostsParseResult`.

    ``start_line`` is the 1-based line number of the first line, so callers
    parsing a fragment can keep absolute numbering.  Raises
    :class:`HostsParseError` for non-string input or a non-positive
    ``start_line``.
    """
    if not isinstance(text, str):
        raise HostsParseError(f"text must be a string, got {type(text).__name__}")
    if not isinstance(start_line, int) or isinstance(start_line, bool):
        raise HostsParseError("start_line must be an int")
    if start_line < 1:
        raise HostsParseError("start_line must be >= 1")

    entries: list[HostsEntry] = []
    invalid: list[InvalidHostsLine] = []
    ignored = 0
    for offset, line in enumerate(text.splitlines()):
        parsed = parse_hosts_line(line, start_line + offset)
        if parsed is None:
            ignored += 1
        elif isinstance(parsed, HostsEntry):
            entries.append(parsed)
        else:
            invalid.append(parsed)
    return HostsParseResult(
        entries=tuple(entries), invalid=tuple(invalid), ignored=ignored
    )


def parse_hosts_file(path: str, *, encoding: str = "utf-8") -> HostsParseResult:
    """Read ``path`` and parse it as a hosts file.

    Raises :class:`HostsParseError` when the file cannot be read or decoded.
    """
    if not isinstance(path, str) or not path:
        raise HostsParseError("path must be a non-empty string")
    try:
        with open(path, encoding=encoding) as handle:
            text = handle.read()
    except OSError as exc:
        raise HostsParseError(f"cannot read hosts file {path!r}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise HostsParseError(f"cannot decode hosts file {path!r}: {exc}") from exc
    return parse_hosts_text(text)


def format_entry(entry: HostsEntry) -> str:
    """Render ``entry`` back to a single hosts line (no trailing newline)."""
    if not isinstance(entry, HostsEntry):
        raise HostsParseError(
            f"expected HostsEntry, got {type(entry).__name__}"
        )
    return " ".join((entry.address, *entry.hostnames))


def iter_entries(result: HostsParseResult) -> Iterable[HostsEntry]:
    """Yield the valid entries of ``result`` in file order."""
    if not isinstance(result, HostsParseResult):
        raise HostsParseError(
            f"expected HostsParseResult, got {type(result).__name__}"
        )
    yield from result.entries
