"""Parse ``/etc/hosts`` style text into address-to-hostname entries.

Each non-blank line holds an IPv4 or IPv6 address followed by one or more
whitespace-separated hostnames.  A ``#`` starts a comment that runs to the end
of the line; blank and comment-only lines are skipped.

Lines that cannot be used are never silently dropped: an invalid address, a
missing hostname or a malformed hostname rejects the whole line and records a
:class:`HostsIssue` with its 1-based line number.  Addresses are normalized to
their canonical :mod:`ipaddress` form and hostnames are lower-cased, so equal
inputs always produce equal results.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

INVALID_ADDRESS = "invalid address"
MISSING_HOSTNAME = "missing hostname"
INVALID_HOSTNAME = "invalid hostname"

_MAX_HOSTNAME_LENGTH = 253
_LABEL_RE = re.compile(r"\A[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")


@dataclass(frozen=True)
class HostsEntry:
    """A valid hosts line: one address and the hostnames it maps to."""

    line_number: int
    address: str
    version: int
    hostnames: tuple[str, ...]


@dataclass(frozen=True)
class HostsIssue:
    """A rejected hosts line and the reason it was rejected."""

    line_number: int
    reason: str
    token: str


@dataclass(frozen=True)
class HostsParseResult:
    """Valid entries and flagged issues, both in file order."""

    entries: tuple[HostsEntry, ...]
    issues: tuple[HostsIssue, ...]


def is_valid_hostname(name: str) -> bool:
    """Return whether ``name`` is an RFC 1123 hostname (case-insensitive)."""
    if not name or len(name) > _MAX_HOSTNAME_LENGTH:
        return False
    return all(_LABEL_RE.match(label) for label in name.lower().split("."))


def parse_hosts_line(line: str, line_number: int) -> HostsEntry | HostsIssue | None:
    """Parse one hosts line; return ``None`` for blank or comment-only lines."""
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if isinstance(line_number, bool) or not isinstance(line_number, int):
        raise TypeError("line_number must be int")
    if line_number < 1:
        raise ValueError("line_number must be >= 1")

    fields = line.split("#", 1)[0].split()
    if not fields:
        return None

    raw_address, names = fields[0], fields[1:]
    try:
        address = ipaddress.ip_address(raw_address)
    except ValueError:
        return HostsIssue(line_number, INVALID_ADDRESS, raw_address)
    if not names:
        return HostsIssue(line_number, MISSING_HOSTNAME, raw_address)
    for name in names:
        if not is_valid_hostname(name):
            return HostsIssue(line_number, INVALID_HOSTNAME, name)

    hostnames = tuple(dict.fromkeys(name.lower() for name in names))
    return HostsEntry(line_number, str(address), address.version, hostnames)


def parse_hosts(text: str) -> HostsParseResult:
    """Parse the full contents of a hosts file."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    entries: list[HostsEntry] = []
    issues: list[HostsIssue] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        parsed = parse_hosts_line(line, line_number)
        if isinstance(parsed, HostsEntry):
            entries.append(parsed)
        elif isinstance(parsed, HostsIssue):
            issues.append(parsed)
    return HostsParseResult(tuple(entries), tuple(issues))


def hostname_map(result: HostsParseResult) -> dict[str, tuple[str, ...]]:
    """Map each hostname to its addresses in file order, keys sorted."""
    addresses: dict[str, dict[str, None]] = {}
    for entry in result.entries:
        for name in entry.hostnames:
            addresses.setdefault(name, {})[entry.address] = None
    return {name: tuple(addresses[name]) for name in sorted(addresses)}
