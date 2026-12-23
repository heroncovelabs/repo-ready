"""Parse ``/etc/hosts``-format text into IP address to hostname entries.

Each non-blank, non-comment line is ``<address> <hostname> [<hostname> ...]``.
Everything from ``#`` to the end of a line is a comment, and both full-line
and trailing comments are ignored.  Whitespace of any kind separates tokens,
so tabs and runs of spaces are accepted.

Addresses may be IPv4 or IPv6.  They are normalized with :mod:`ipaddress`, so
``FE80::0001`` is reported as ``fe80::1`` and the output is deterministic.
Hostnames keep their original spelling and are de-duplicated per line in
first-seen order.

Lines that cannot be turned into an entry are never dropped silently.  They
are returned as :class:`InvalidHostsEntry` records with a stable ``reason``
code, so callers can report or fail on them:

* :data:`REASON_INVALID_ADDRESS` - the first token is not an IP address.
* :data:`REASON_MISSING_HOSTNAME` - an address with no hostname after it.
* :data:`REASON_INVALID_HOSTNAME` - at least one hostname is not a valid
  DNS name (RFC 1123 labels, at most 63 characters each and 253 in total).

A leading UTF-8 byte order mark is ignored.  Parsing never raises for bad
content; only a wrong argument type or an undecodable file raises.
"""

from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass
from ipaddress import IPv4Address, IPv6Address

__all__ = [
    "REASON_INVALID_ADDRESS",
    "REASON_INVALID_HOSTNAME",
    "REASON_MISSING_HOSTNAME",
    "HostsEntry",
    "HostsFileError",
    "HostsFileResult",
    "InvalidHostsEntry",
    "addresses_for_hostname",
    "is_valid_hostname",
    "parse_hosts_file",
    "parse_hosts_text",
]

REASON_INVALID_ADDRESS = "invalid_address"
REASON_MISSING_HOSTNAME = "missing_hostname"
REASON_INVALID_HOSTNAME = "invalid_hostname"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_MAX_HOSTNAME_LENGTH = 253
_HOSTNAME_LABEL_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")


class HostsFileError(ValueError):
    """Raised when a hosts file cannot be read as UTF-8 text."""


@dataclass(frozen=True)
class HostsEntry:
    """One valid line: an address and the hostnames it maps to.

    ``line_number`` is 1-based and counts every physical line, including
    comments and blank lines.  ``version`` is 4 or 6.
    """

    line_number: int
    address: str
    version: int
    hostnames: tuple[str, ...]


@dataclass(frozen=True)
class InvalidHostsEntry:
    """One line that could not be parsed, with the reason it was rejected.

    ``content`` is the line with its comment and surrounding whitespace
    removed.  ``reason`` is one of the ``REASON_*`` constants.
    """

    line_number: int
    content: str
    reason: str


@dataclass(frozen=True)
class HostsFileResult:
    """Entries and rejected lines, both in source order."""

    entries: tuple[HostsEntry, ...]
    invalid: tuple[InvalidHostsEntry, ...]

    @property
    def valid(self) -> bool:
        """True when no line was rejected."""
        return not self.invalid


def is_valid_hostname(name: str) -> bool:
    """Return True if ``name`` is a dotted DNS name made of valid labels.

    Each label is 1 to 63 ASCII letters, digits or hyphens and does not start
    or end with a hyphen.  The whole name is at most 253 characters.  A
    trailing dot is not accepted.
    """
    if not name or len(name) > _MAX_HOSTNAME_LENGTH:
        return False
    return all(_HOSTNAME_LABEL_RE.fullmatch(label) for label in name.split("."))


def _parse_address(token: str) -> IPv4Address | IPv6Address | None:
    try:
        return ipaddress.ip_address(token)
    except ValueError:
        return None


def parse_hosts_text(text: str) -> HostsFileResult:
    """Parse hosts-format ``text`` into entries and rejected lines.

    Raises:
        TypeError: if ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"hosts text must be str, not {type(text).__name__}")

    entries: list[HostsEntry] = []
    invalid: list[InvalidHostsEntry] = []
    for line_number, raw_line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        content = raw_line.split("#", 1)[0].strip()
        if not content:
            continue

        address_token, *hostnames = content.split()
        address = _parse_address(address_token)
        if address is None:
            invalid.append(InvalidHostsEntry(line_number, content, REASON_INVALID_ADDRESS))
            continue
        if not hostnames:
            invalid.append(InvalidHostsEntry(line_number, content, REASON_MISSING_HOSTNAME))
            continue
        if not all(is_valid_hostname(name) for name in hostnames):
            invalid.append(InvalidHostsEntry(line_number, content, REASON_INVALID_HOSTNAME))
            continue

        entries.append(
            HostsEntry(
                line_number=line_number,
                address=str(address),
                version=address.version,
                hostnames=tuple(dict.fromkeys(hostnames)),
            )
        )

    return HostsFileResult(entries=tuple(entries), invalid=tuple(invalid))


def parse_hosts_file(path: str | os.PathLike[str]) -> HostsFileResult:
    """Read the hosts file at ``path`` as UTF-8 and parse it.

    Raises:
        OSError: if the file cannot be opened or read.
        HostsFileError: if the file is not valid UTF-8.
    """
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HostsFileError(f"hosts file is not valid UTF-8: {os.fspath(path)}") from None
    return parse_hosts_text(text)


def addresses_for_hostname(result: HostsFileResult, hostname: str) -> tuple[str, ...]:
    """Return the addresses that map ``hostname``, in source order.

    The match is case-insensitive, as host names are in ``/etc/hosts``.
    Duplicate addresses are reported once.  An unknown name gives ``()``.
    """
    wanted = hostname.lower()
    return tuple(
        dict.fromkeys(
            entry.address
            for entry in result.entries
            if any(name.lower() == wanted for name in entry.hostnames)
        )
    )
