"""Parse /etc/hosts-format text into IP-to-hostname entries.

Each non-blank, non-comment line is ``<ip> <hostname> [<hostname> ...]``.
Text after ``#`` is ignored. Lines whose address is not a valid IPv4 or IPv6
address, or that list no hostnames, are reported as invalid rather than
raising, so one bad line does not hide the rest of the file.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HostsEntry:
    """A valid hosts line: one normalised IP mapped to one or more hostnames."""

    line_number: int
    ip: str
    ip_version: int
    hostnames: tuple[str, ...]


@dataclass(frozen=True)
class InvalidHostsLine:
    """A hosts line that could not be parsed, with the reason it was flagged."""

    line_number: int
    raw: str
    reason: str


@dataclass(frozen=True)
class HostsParseResult:
    """Parse outcome: valid entries and flagged lines, both in file order."""

    entries: tuple[HostsEntry, ...]
    invalid: tuple[InvalidHostsLine, ...]

    @property
    def is_valid(self) -> bool:
        """True when no line was flagged as invalid."""
        return not self.invalid

    def ip_to_hostnames(self) -> dict[str, tuple[str, ...]]:
        """Map each IP to its hostnames, merged across lines in first-seen order."""
        mapping: dict[str, list[str]] = {}
        for entry in self.entries:
            names = mapping.setdefault(entry.ip, [])
            for name in entry.hostnames:
                if name not in names:
                    names.append(name)
        return {ip: tuple(names) for ip, names in mapping.items()}


def parse_hosts_text(text: str) -> HostsParseResult:
    """Parse hosts-format text.

    Raises TypeError when ``text`` is not a string. Malformed lines never
    raise; they are returned in ``invalid`` with a reason.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    entries: list[HostsEntry] = []
    invalid: list[InvalidHostsLine] = []

    for line_number, raw in enumerate(text.splitlines(), start=1):
        content = raw.split("#", 1)[0].strip()
        if not content:
            continue
        tokens = content.split()
        ip_token = tokens[0]
        try:
            address = ipaddress.ip_address(ip_token)
        except ValueError:
            invalid.append(
                InvalidHostsLine(
                    line_number=line_number,
                    raw=raw,
                    reason=f"invalid IP address: {ip_token!r}",
                )
            )
            continue
        hostnames = tuple(tokens[1:])
        if not hostnames:
            invalid.append(
                InvalidHostsLine(
                    line_number=line_number,
                    raw=raw,
                    reason="no hostnames listed for address",
                )
            )
            continue
        entries.append(
            HostsEntry(
                line_number=line_number,
                ip=str(address),
                ip_version=address.version,
                hostnames=hostnames,
            )
        )

    return HostsParseResult(entries=tuple(entries), invalid=tuple(invalid))


def parse_hosts_file(path: str | Path) -> HostsParseResult:
    """Read a hosts file as UTF-8 and parse it.

    Raises FileNotFoundError / OSError if the file cannot be read.
    """
    text = Path(path).read_text(encoding="utf-8")
    return parse_hosts_text(text)
