"""Pick servers from an nginx-style upstream list with smooth weighted round-robin.

Pure standard library; nothing is resolved or contacted.

``parse_server_list`` accepts ``server <address> [parameters];`` statements,
either bare or wrapped in one ``upstream <name> { ... }`` block. Comments are
ignored, as are the ``zone`` and ``keepalive*`` directives, which do not affect
selection. Other directives (including other balancing methods such as
``least_conn`` or ``ip_hash``) are rejected.

Selection follows nginx's smooth weighted round-robin for healthy peers:

- Servers flagged ``down``, or named in the ``down`` argument, are excluded.
- ``backup`` servers are used only when no primary server is available.
- Ties go to the server listed first.

``max_fails``, ``fail_timeout``, ``max_conns``, ``slow_start`` and ``resolve``
are accepted but not simulated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "MAX_WEIGHT",
    "NoAvailableServerError",
    "SmoothWeightedPicker",
    "UpstreamConfigError",
    "UpstreamServer",
    "parse_server_list",
    "pick_servers",
]

MAX_WEIGHT = 1_000_000

_TOKEN_RE = re.compile(r"#.*|[{};]|[^\s{};]+")
_NUMBER_RE = re.compile(r"[0-9]+")
_HOST_RE = re.compile(r"(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9_.-]+)(?::(?P<port>[0-9]{1,5}))?")
_PASSIVE_VALUE_PARAMS = ("max_fails", "fail_timeout", "max_conns", "slow_start")
_IGNORED_DIRECTIVES = ("zone", "keepalive", "keepalive_requests", "keepalive_time", "keepalive_timeout")


class UpstreamConfigError(ValueError):
    """The server list or a picker argument is invalid."""


class NoAvailableServerError(RuntimeError):
    """A selection was requested but every server is marked down."""


@dataclass(frozen=True)
class UpstreamServer:
    """One ``server`` entry of an upstream list."""

    address: str
    weight: int = 1
    down: bool = False
    backup: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.address, str) or not self.address:
            raise UpstreamConfigError("server address must be a non-empty string")
        if type(self.weight) is not int or not 1 <= self.weight <= MAX_WEIGHT:
            raise UpstreamConfigError(f"weight must be an integer from 1 to {MAX_WEIGHT}")


def _valid_address(address: str) -> bool:
    if address.startswith("unix:"):
        return len(address) > len("unix:")
    match = _HOST_RE.fullmatch(address)
    if match is None:
        return False
    port = match.group("port")
    return port is None or 1 <= int(port) <= 65535


def _statements(text: str) -> list[tuple[int, list[str]]]:
    """Split ``text`` into ``(line, words)`` statements, unwrapping ``upstream``."""
    statements: list[tuple[int, list[str]]] = []
    words: list[str] = []
    start = 0
    in_block = False
    block_closed = False

    for number, line in enumerate(text.splitlines(), start=1):
        for token in _TOKEN_RE.findall(line):
            if token.startswith("#"):
                continue
            if block_closed:
                raise UpstreamConfigError(f"line {number}: unexpected content after upstream block")
            if token == "{":
                if in_block or statements or len(words) != 2 or words[0] != "upstream":
                    raise UpstreamConfigError(f"line {number}: unexpected '{{'")
                in_block = True
                words = []
            elif token == "}":
                if not in_block or words:
                    raise UpstreamConfigError(f"line {number}: unexpected '}}'")
                in_block = False
                block_closed = True
            elif token == ";":
                if not words:
                    raise UpstreamConfigError(f"line {number}: empty statement")
                statements.append((start, words))
                words = []
            else:
                if not words:
                    start = number
                words.append(token)

    if words:
        raise UpstreamConfigError(f"line {start}: statement is missing ';'")
    if in_block:
        raise UpstreamConfigError("upstream block is missing '}'")
    return statements


def _parse_server(line: int, words: list[str]) -> UpstreamServer:
    if len(words) < 2 or not _valid_address(words[1]):
        raise UpstreamConfigError(f"line {line}: missing or invalid server address")

    weight = 1
    flags: set[str] = set()
    seen: set[str] = set()
    for param in words[2:]:
        key, separator, value = param.partition("=")
        if key in seen:
            raise UpstreamConfigError(f"line {line}: duplicate parameter {key!r}")
        seen.add(key)
        if key == "weight" and separator:
            digits = value.lstrip("0")
            if (
                not _NUMBER_RE.fullmatch(value)
                or not digits
                or len(digits) > len(str(MAX_WEIGHT))
                or int(digits) > MAX_WEIGHT
            ):
                raise UpstreamConfigError(f"line {line}: weight must be an integer from 1 to {MAX_WEIGHT}")
            weight = int(digits)
        elif param in ("down", "backup", "resolve"):
            flags.add(param)
        elif not (key in _PASSIVE_VALUE_PARAMS and value):
            raise UpstreamConfigError(f"line {line}: unsupported parameter {param!r}")

    return UpstreamServer(words[1], weight, "down" in flags, "backup" in flags)


def parse_server_list(text: str) -> tuple[UpstreamServer, ...]:
    """Parse ``text`` into servers, preserving the order in which they are listed."""
    if not isinstance(text, str):
        raise UpstreamConfigError("server list must be a string")

    servers: list[UpstreamServer] = []
    for line, words in _statements(text):
        if words[0] == "server":
            servers.append(_parse_server(line, words))
        elif words[0] not in _IGNORED_DIRECTIVES:
            raise UpstreamConfigError(f"line {line}: unsupported directive {words[0]!r}")
    if not servers:
        raise UpstreamConfigError("server list contains no servers")
    return tuple(servers)


class SmoothWeightedPicker:
    """Stateful smooth weighted round-robin over the available servers."""

    def __init__(self, servers: Iterable[UpstreamServer], down: Iterable[str] = ()) -> None:
        listed = tuple(servers)
        if not listed:
            raise UpstreamConfigError("server list contains no servers")
        if isinstance(down, str):
            raise UpstreamConfigError("down must be a collection of addresses, not a string")
        marked = set(down)
        unknown = marked - {server.address for server in listed}
        if unknown:
            names = ", ".join(sorted(repr(address) for address in unknown))
            raise UpstreamConfigError(f"unknown down server(s): {names}")

        up = [s for s in listed if not s.down and s.address not in marked]
        primaries = [s for s in up if not s.backup]
        self._peers = tuple(primaries or up)
        self._current = [0] * len(self._peers)
        self._total = sum(peer.weight for peer in self._peers)

    def pick(self) -> UpstreamServer:
        """Return the next server and advance the rotation."""
        if not self._peers:
            raise NoAvailableServerError("no available server: all are marked down")
        for index, peer in enumerate(self._peers):
            self._current[index] += peer.weight
        # max() keeps the first of equal values, so ties follow list order.
        best = max(range(len(self._peers)), key=self._current.__getitem__)
        self._current[best] -= self._total
        return self._peers[best]


def pick_servers(text: str, count: int, down: Iterable[str] = ()) -> list[str]:
    """Return the addresses of the first ``count`` selections from ``text``."""
    if type(count) is not int or count < 0:
        raise UpstreamConfigError("count must be a non-negative integer")
    picker = SmoothWeightedPicker(parse_server_list(text), down)
    return [picker.pick().address for _ in range(count)]
