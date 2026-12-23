"""Parse /etc/hosts-format text into address-to-hostname entries.

Each non-comment line is ``<address> <hostname> [<hostname> ...]``.  Text
after ``#`` is a comment and blank lines are skipped.  Addresses are checked
with :mod:`ipaddress`, so IPv4 and IPv6 are both accepted and normalised to
their canonical text form (``2001:DB8::0001`` becomes ``2001:db8::1``).

Lines that cannot be used are not dropped silently: they are returned in
:attr:`HostsFileResult.invalid` with a 1-based line number and a reason.
Parsing never raises for malformed content; only a non-string input raises.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass

REASON_INVALID_ADDRESS = "invalid IP address"
REASON_NO_HOSTNAMES = "no hostnames after address"


@dataclass(frozen=True)
class HostEntry:
    """One valid hosts line: a canonical address and its hostnames.

    ``version`` is 4 or 6.  ``hostnames`` keeps the order written in the file.
    """

    line_number: int
    address: str
    version: int
    hostnames: tuple[str, ...]


@dataclass(frozen=True)
class InvalidHostsLine:
    """A hosts line that was flagged, with the reason it was rejected.

    ``text`` is the line content with any trailing comment and surrounding
    whitespace removed.
    """

    line_number: int
    text: str
    reason: str


@dataclass(frozen=True)
class HostsFileResult:
    """Valid entries and flagged lines, both in file order."""

    entries: tuple[HostEntry, ...]
    invalid: tuple[InvalidHostsLine, ...]

    @property
    def hostnames(self) -> tuple[str, ...]:
        """All hostnames from valid entries, in file order, with duplicates kept."""
        return tuple(name for entry in self.entries for name in entry.hostnames)


def _strip_comment(raw_line: str) -> str:
    """Return the line without its ``#`` comment and surrounding whitespace."""
    return raw_line.split("#", 1)[0].strip()


def _parse_line(
    line_number: int, content: str
) -> HostEntry | InvalidHostsLine:
    """Classify one non-empty, comment-free line."""
    tokens = content.split()
    try:
        address = ipaddress.ip_address(tokens[0])
    except ValueError:
        return InvalidHostsLine(line_number, content, REASON_INVALID_ADDRESS)
    if len(tokens) < 2:
        return InvalidHostsLine(line_number, content, REASON_NO_HOSTNAMES)
    return HostEntry(
        line_number=line_number,
        address=str(address),
        version=address.version,
        hostnames=tuple(tokens[1:]),
    )


def parse_hosts(text: str) -> HostsFileResult:
    """Parse hosts-file text into a :class:`HostsFileResult`.

    Comments (``#`` to end of line) and blank lines are ignored.  Each
    remaining line is either a valid entry or an invalid line, which is
    flagged with :data:`REASON_INVALID_ADDRESS` (the first field is not an
    IPv4 or IPv6 address) or :data:`REASON_NO_HOSTNAMES` (the address has no
    hostname after it).  Empty or comment-only input yields an empty result.

    Raises:
        TypeError: if ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    entries: list[HostEntry] = []
    invalid: list[InvalidHostsLine] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        content = _strip_comment(raw_line)
        if not content:
            continue
        outcome = _parse_line(line_number, content)
        if isinstance(outcome, HostEntry):
            entries.append(outcome)
        else:
            invalid.append(outcome)
    return HostsFileResult(entries=tuple(entries), invalid=tuple(invalid))
