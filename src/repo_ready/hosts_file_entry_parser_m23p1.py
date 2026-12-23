"""Parse /etc/hosts style text into deterministic entries.

Comments (``#`` to end of line) and blank lines are ignored.  Lines whose
address is not a valid IPv4/IPv6 address, lines without hostnames and lines
with malformed hostnames are flagged as :class:`HostsIssue` records rather
than silently dropped.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

_LABEL_RE = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?$")


class HostsParseError(ValueError):
    """Raised in strict mode when the input contains an invalid line."""


@dataclass(frozen=True)
class HostsEntry:
    line_number: int
    address: str
    version: int
    hostnames: tuple[str, ...]


@dataclass(frozen=True)
class HostsIssue:
    line_number: int
    line: str
    reason: str


@dataclass(frozen=True)
class HostsParseResult:
    entries: tuple[HostsEntry, ...]
    issues: tuple[HostsIssue, ...]


def strip_comment(line: str) -> str:
    """Return ``line`` without a trailing ``#`` comment, stripped."""
    return line.split("#", 1)[0].strip()


def is_valid_hostname(name: str) -> bool:
    """Return True for a syntactically valid hostname (optional trailing dot)."""
    if not isinstance(name, str):
        return False
    if name.endswith("."):
        name = name[:-1]
    if not name or len(name) > 253:
        return False
    return all(_LABEL_RE.match(label) for label in name.split("."))


def parse_hosts_line(line: str, line_number: int = 1) -> HostsEntry | HostsIssue | None:
    """Parse one line. Returns None for blank/comment-only lines."""
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    body = strip_comment(line)
    if not body:
        return None
    raw = line.strip()
    parts = body.split()
    address = parts[0]
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return HostsIssue(line_number, raw, f"invalid IP address: {address}")
    names = parts[1:]
    if not names:
        return HostsIssue(line_number, raw, "no hostnames for address")
    for name in names:
        if not is_valid_hostname(name):
            return HostsIssue(line_number, raw, f"invalid hostname: {name}")
    return HostsEntry(line_number, str(ip), ip.version, tuple(names))


def parse_hosts(text: str, strict: bool = False) -> HostsParseResult:
    """Parse hosts-file ``text``; entries and issues keep line order.

    With ``strict=True`` the first issue raises :class:`HostsParseError`.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    entries: list[HostsEntry] = []
    issues: list[HostsIssue] = []
    for number, line in enumerate(text.splitlines(), start=1):
        result = parse_hosts_line(line.lstrip("\ufeff"), number)
        if result is None:
            continue
        if isinstance(result, HostsIssue):
            if strict:
                raise HostsParseError(f"line {number}: {result.reason}")
            issues.append(result)
        else:
            entries.append(result)
    return HostsParseResult(tuple(entries), tuple(issues))


def build_host_map(result: HostsParseResult) -> dict[str, tuple[str, ...]]:
    """Map lowercase hostname -> addresses (first-seen order, de-duplicated)."""
    mapping: dict[str, list[str]] = {}
    for entry in result.entries:
        for name in entry.hostnames:
            addrs = mapping.setdefault(name.lower(), [])
            if entry.address not in addrs:
                addrs.append(entry.address)
    return {k: tuple(v) for k, v in sorted(mapping.items())}
