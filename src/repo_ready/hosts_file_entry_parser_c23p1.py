"""Parse ``/etc/hosts``-format text into address-to-hostname entries.

Each non-blank line maps one IPv4 or IPv6 address to one or more hostnames,
separated by whitespace. A ``#`` starts a comment that runs to the end of the
line, and comment-only or blank lines are ignored. Lines that cannot be read as
an entry are not dropped silently: they are reported in
:attr:`HostsFileReport.invalid` with a machine-readable reason:

* ``invalid_ip``: the first field is not a valid IPv4 or IPv6 address
  (scoped IPv6 addresses such as ``fe80::1%eth0`` are rejected).
* ``missing_hostname``: the line holds an address but no hostname.
* ``invalid_hostname``: at least one hostname is not a valid RFC 1123 name.

A line is either wholly an entry or wholly invalid; there is no partial result.
Addresses are normalised to their canonical text form, so ``0:0::1`` is reported
as ``::1``. Output order follows input order, which makes results deterministic.

Only the Python standard library is used.
"""

from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass

__all__ = [
    "HostsEntry",
    "HostsFileReport",
    "InvalidHostsEntry",
    "parse_hosts_file",
    "parse_hosts_text",
]

REASON_INVALID_IP = "invalid_ip"
REASON_MISSING_HOSTNAME = "missing_hostname"
REASON_INVALID_HOSTNAME = "invalid_hostname"

_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_HOSTNAME_RE = re.compile(rf"{_LABEL}(?:\.{_LABEL})*")
_MAX_HOSTNAME_LENGTH = 253


@dataclass(frozen=True)
class HostsEntry:
    """One valid ``/etc/hosts`` line.

    ``line`` is the 1-based line number, ``address`` the canonical IP text,
    ``version`` either 4 or 6, and ``hostnames`` the names in input order.
    """

    line: int
    address: str
    version: int
    hostnames: tuple[str, ...]


@dataclass(frozen=True)
class InvalidHostsEntry:
    """One line that could not be parsed as an entry.

    ``text`` is the line with its comment removed and surrounding whitespace
    stripped; ``reason`` is one of the ``REASON_*`` constants in this module.
    """

    line: int
    text: str
    reason: str


@dataclass(frozen=True)
class HostsFileReport:
    """Result of parsing a hosts file: valid ``entries`` and flagged ``invalid`` lines."""

    entries: tuple[HostsEntry, ...]
    invalid: tuple[InvalidHostsEntry, ...]

    @property
    def ok(self) -> bool:
        """True when no line was flagged as invalid."""
        return not self.invalid

    def hostnames_for(self, address: str) -> tuple[str, ...]:
        """Return every hostname mapped to ``address`` in input order.

        ``address`` is compared in canonical form, so ``0:0::1`` finds ``::1``.
        Unknown or unparseable addresses yield an empty tuple.
        """
        try:
            canonical = str(ipaddress.ip_address(address))
        except ValueError:
            return ()
        names: list[str] = []
        for entry in self.entries:
            if entry.address == canonical:
                names.extend(entry.hostnames)
        return tuple(names)


def _normalise_address(token: str) -> tuple[str, int] | None:
    """Return ``(canonical_text, version)`` for a valid IP token, else ``None``."""
    if "%" in token:
        return None
    try:
        address = ipaddress.ip_address(token)
    except ValueError:
        return None
    return str(address), address.version


def _is_valid_hostname(name: str) -> bool:
    if len(name) > _MAX_HOSTNAME_LENGTH:
        return False
    return _HOSTNAME_RE.fullmatch(name) is not None


def _parse_line(line_number: int, raw: str) -> HostsEntry | InvalidHostsEntry | None:
    """Parse one physical line; return ``None`` for blank or comment-only lines."""
    content = raw.split("#", 1)[0].strip()
    if not content:
        return None

    fields = content.split()
    address_token, names = fields[0], fields[1:]

    parsed = _normalise_address(address_token)
    if parsed is None:
        return InvalidHostsEntry(line_number, content, REASON_INVALID_IP)
    if not names:
        return InvalidHostsEntry(line_number, content, REASON_MISSING_HOSTNAME)
    if not all(_is_valid_hostname(name) for name in names):
        return InvalidHostsEntry(line_number, content, REASON_INVALID_HOSTNAME)

    address, version = parsed
    return HostsEntry(line_number, address, version, tuple(names))


def parse_hosts_text(content: str) -> HostsFileReport:
    """Parse hosts-file text and return valid entries plus flagged invalid lines.

    Raises :class:`TypeError` if ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise TypeError(f"content must be str, not {type(content).__name__}")

    entries: list[HostsEntry] = []
    invalid: list[InvalidHostsEntry] = []
    for number, raw in enumerate(content.splitlines(), start=1):
        result = _parse_line(number, raw)
        if result is None:
            continue
        if isinstance(result, HostsEntry):
            entries.append(result)
        else:
            invalid.append(result)
    return HostsFileReport(tuple(entries), tuple(invalid))


def parse_hosts_file(path: str | os.PathLike[str]) -> HostsFileReport:
    """Read ``path`` as UTF-8 and parse it with :func:`parse_hosts_text`.

    Raises :class:`UnicodeDecodeError` if the file is not valid UTF-8 and
    :class:`OSError` if it cannot be read.
    """
    with open(path, "rb") as handle:
        data = handle.read()
    return parse_hosts_text(data.decode("utf-8"))
