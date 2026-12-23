"""Deterministic smooth weighted round-robin over nginx-style upstream servers.

``parse_upstream`` reads a server list where each non-blank line looks like an
nginx ``upstream`` entry::

    server 10.0.0.1:8080 weight=5;
    server 10.0.0.2:8080 down;
    10.0.0.3:8080 weight=2      # the ``server`` keyword and ``;`` are optional

Blank lines and ``#`` comments are ignored.  Only the ``weight=N`` (positive
integer, default 1) and ``down`` parameters are understood; anything else is
rejected with :class:`ValueError`, as are duplicate addresses.

``pick_sequence`` then runs nginx's smooth weighted round-robin over the
servers that are not marked ``down``: each round every server's current weight
grows by its weight, the server with the highest current weight is chosen
(ties go to the server listed first) and its current weight drops by the total
weight.  The algorithm has no randomness, so identical inputs always yield
identical selections.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "UpstreamServer",
    "parse_server_line",
    "parse_upstream",
    "pick_sequence",
]


@dataclass(frozen=True)
class UpstreamServer:
    """One upstream entry: its address, positive weight and ``down`` flag."""

    address: str
    weight: int = 1
    down: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.address, str) or not self.address.strip():
            raise ValueError("address must be a non-empty string")
        if any(ch.isspace() for ch in self.address):
            raise ValueError(f"address must not contain whitespace: {self.address!r}")
        if isinstance(self.weight, bool) or not isinstance(self.weight, int):
            raise TypeError("weight must be an integer")
        if self.weight < 1:
            raise ValueError(f"weight must be a positive integer, got {self.weight}")
        if not isinstance(self.down, bool):
            raise TypeError("down must be a boolean")


def _parse_weight(raw: str, line: str) -> int:
    if not (raw.isascii() and raw.isdigit()):
        raise ValueError(f"invalid weight {raw!r} in line {line!r}")
    weight = int(raw)
    if weight < 1:
        raise ValueError(f"weight must be a positive integer in line {line!r}")
    return weight


def parse_server_line(line: str) -> UpstreamServer:
    """Parse a single server entry such as ``server host:80 weight=3 down;``."""
    if not isinstance(line, str):
        raise TypeError("line must be a string")
    text = line.split("#", 1)[0].strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()
    tokens = text.split()
    if tokens and tokens[0] == "server":
        tokens = tokens[1:]
    if not tokens:
        raise ValueError(f"missing server address in line {line!r}")

    address, params = tokens[0], tokens[1:]
    if ";" in address or "=" in address:
        raise ValueError(f"invalid server address {address!r} in line {line!r}")

    weight: int | None = None
    down = False
    for param in params:
        if param == "down":
            if down:
                raise ValueError(f"duplicate 'down' in line {line!r}")
            down = True
        elif param.startswith("weight="):
            if weight is not None:
                raise ValueError(f"duplicate 'weight' in line {line!r}")
            weight = _parse_weight(param[len("weight=") :], line)
        else:
            raise ValueError(f"unsupported parameter {param!r} in line {line!r}")
    return UpstreamServer(address=address, weight=1 if weight is None else weight, down=down)


def parse_upstream(text: str) -> list[UpstreamServer]:
    """Parse a multi-line server list, keeping the order of appearance."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    servers: list[UpstreamServer] = []
    seen: set[str] = set()
    for line in text.splitlines():
        if not line.split("#", 1)[0].strip():
            continue
        server = parse_server_line(line)
        if server.address in seen:
            raise ValueError(f"duplicate server address {server.address!r}")
        seen.add(server.address)
        servers.append(server)
    return servers


def pick_sequence(servers: Sequence[UpstreamServer], count: int) -> list[str]:
    """Return the addresses of the next ``count`` smooth weighted selections.

    Servers marked ``down`` are never selected.  Raises :class:`ValueError` if
    ``count`` is negative or, when ``count`` is positive, no server is up.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    for server in servers:
        if not isinstance(server, UpstreamServer):
            raise TypeError("servers must contain UpstreamServer instances")

    live = [server for server in servers if not server.down]
    if count == 0:
        return []
    if not live:
        raise ValueError("no available servers: all servers are down or the list is empty")

    total = sum(server.weight for server in live)
    current = [0] * len(live)
    picks: list[str] = []
    for _ in range(count):
        best = 0
        for index, server in enumerate(live):
            current[index] += server.weight
            if current[index] > current[best]:
                best = index
        current[best] -= total
        picks.append(live[best].address)
    return picks
