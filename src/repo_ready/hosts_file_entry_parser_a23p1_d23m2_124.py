"""Parser for /etc/hosts formatted text.

Each non-comment line has the form ``<ip> <hostname> [<alias> ...]``. Text after
``#`` is a comment. Blank and comment-only lines are skipped. Lines whose address
is not a valid IPv4 or IPv6 literal, that have no hostnames, or whose hostnames
are malformed are reported as invalid entries rather than raising, so that one
bad line does not hide the rest of the file.

Results keep the input order, so parsing the same text always yields the same
output.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

__all__ = [
    "HostsEntry",
    "InvalidHostsLine",
    "HostsParseResult",
    "parse_hosts_text",
    "parse_hosts_file",
]

_MAX_HOSTNAME_LENGTH = 253
_MAX_LABEL_LENGTH = 63
_LABEL_RE = re.compile(r"^[A-Za-z0-9_]([A-Za-z0-9_-]*[A-Za-z0-9_])?$")


@dataclass(frozen=True)
class HostsEntry:
    """A valid mapping from an IP address to one or more hostnames."""

    line_number: int
    ip: str
    ip_version: int
    hostnames: tuple[str, ...]


@dataclass(frozen=True)
class InvalidHostsLine:
    """A non-comment line that could not be parsed into an entry."""

    line_number: int
    raw: str
    reason: str


@dataclass
class HostsParseResult:
    """Outcome of parsing a hosts file: valid entries and flagged lines."""

    entries: list[HostsEntry] = field(default_factory=list)
    invalid: list[InvalidHostsLine] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        """True when no invalid lines were flagged."""
        return not self.invalid

    def hostname_map(self) -> dict[str, str]:
        """Map each hostname to the first IP address it was assigned to."""
        mapping: dict[str, str] = {}
        for entry in self.entries:
            for name in entry.hostnames:
                mapping.setdefault(name.lower(), entry.ip)
        return mapping


def _is_valid_hostname(name: str) -> bool:
    if not name or len(name) > _MAX_HOSTNAME_LENGTH:
        return False
    labels = name.split(".")
    if name.endswith("."):
        labels = labels[:-1]
    if not labels:
        return False
    for label in labels:
        if not label or len(label) > _MAX_LABEL_LENGTH:
            return False
        if not _LABEL_RE.match(label):
            return False
    return True


def _parse_line(line_number: int, raw_line: str) -> Union[HostsEntry, InvalidHostsLine, None]:
    content = raw_line.split("#", 1)[0].strip()
    if not content:
        return None
    fields = content.split()
    address = fields[0]
    try:
        parsed_ip = ipaddress.ip_address(address)
    except ValueError:
        return InvalidHostsLine(line_number, raw_line.rstrip("\r\n"), f"invalid IP address: {address!r}")
    names = fields[1:]
    if not names:
        return InvalidHostsLine(line_number, raw_line.rstrip("\r\n"), "no hostnames given")
    for name in names:
        if not _is_valid_hostname(name):
            return InvalidHostsLine(line_number, raw_line.rstrip("\r\n"), f"invalid hostname: {name!r}")
    return HostsEntry(
        line_number=line_number,
        ip=address,
        ip_version=parsed_ip.version,
        hostnames=tuple(names),
    )


def parse_hosts_text(text: str) -> HostsParseResult:
    """Parse hosts-format text into valid entries and flagged invalid lines.

    Raises TypeError if ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    result = HostsParseResult()
    for index, raw_line in enumerate(text.splitlines(), start=1):
        outcome = _parse_line(index, raw_line)
        if outcome is None:
            continue
        if isinstance(outcome, HostsEntry):
            result.entries.append(outcome)
        else:
            result.invalid.append(outcome)
    return result


def parse_hosts_file(path: Union[str, Path]) -> HostsParseResult:
    """Read a hosts file as UTF-8 and parse it.

    Raises TypeError for a non-path argument and FileNotFoundError (from the
    OS) if the file does not exist.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be str or Path, got {type(path).__name__}")
    return parse_hosts_text(Path(path).read_text(encoding="utf-8"))
