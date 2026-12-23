"""Parse weighted upstream server lists and pick servers by smooth weighted round-robin.

Pure standard library.  :func:`parse_server_list` reads nginx-style ``server``
lines, one per line::

    10.0.0.1:8080 weight=5
    10.0.0.2:8080 weight=1 down
    # comments and blank lines are ignored

Each line gives an ``address`` (the first token, no whitespace), optional
``weight=N`` (a positive integer, default 1) and an optional ``down`` flag
marking the server as marked-down.  Duplicate addresses are rejected.

:func:`smooth_weighted_selections` runs the nginx smooth weighted round-robin
algorithm over the servers that are not marked down.  Each step adds every
active server's weight to its current score, picks the highest score (the
earliest server in input order wins ties) and subtracts the total active
weight from the winner.  The output is fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_WEIGHT",
    "UpstreamServer",
    "parse_server_list",
    "smooth_weighted_selections",
]

DEFAULT_WEIGHT = 1


@dataclass(frozen=True)
class UpstreamServer:
    """One upstream server: its address, positive integer weight and down flag."""

    address: str
    weight: int = DEFAULT_WEIGHT
    down: bool = False


def _parse_weight(value: str, line_no: int) -> int:
    digits = value.strip()
    if not digits.isdigit():
        raise ValueError(f"line {line_no}: weight must be a positive integer, got {value!r}")
    weight = int(digits)
    if weight < 1:
        raise ValueError(f"line {line_no}: weight must be at least 1, got {weight}")
    return weight


def _parse_line(line: str, line_no: int) -> UpstreamServer:
    tokens = line.split()
    address = tokens[0]
    weight: int | None = None
    down = False
    for token in tokens[1:]:
        if token == "down":
            if down:
                raise ValueError(f"line {line_no}: duplicate 'down' flag")
            down = True
        elif token.startswith("weight="):
            if weight is not None:
                raise ValueError(f"line {line_no}: duplicate 'weight' option")
            weight = _parse_weight(token[len("weight="):], line_no)
        else:
            raise ValueError(f"line {line_no}: unknown option {token!r}")
    return UpstreamServer(
        address=address,
        weight=DEFAULT_WEIGHT if weight is None else weight,
        down=down,
    )


def parse_server_list(text: str) -> list[UpstreamServer]:
    """Return the servers described by ``text`` in input order.

    Blank lines and ``#`` comments (whole-line or trailing) are ignored.
    Raises :class:`ValueError` for a non-string input, an invalid or duplicate
    weight, an unknown option, a repeated flag or a duplicate address.
    """
    if not isinstance(text, str):
        raise ValueError(f"server list must be a string, got {type(text).__name__}")
    servers: list[UpstreamServer] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        server = _parse_line(line, line_no)
        if server.address in seen:
            raise ValueError(f"line {line_no}: duplicate server address {server.address!r}")
        seen.add(server.address)
        servers.append(server)
    return servers


def _validate_servers(servers: Iterable[UpstreamServer]) -> list[UpstreamServer]:
    checked: list[UpstreamServer] = []
    for server in servers:
        if not isinstance(server, UpstreamServer):
            raise ValueError(f"expected UpstreamServer, got {type(server).__name__}")
        if not server.address or any(ch.isspace() for ch in server.address):
            raise ValueError(f"invalid server address {server.address!r}")
        if isinstance(server.weight, bool) or not isinstance(server.weight, int) or server.weight < 1:
            raise ValueError(f"weight of {server.address!r} must be a positive integer")
        checked.append(server)
    return checked


def smooth_weighted_selections(servers: Sequence[UpstreamServer], count: int) -> list[str]:
    """Return the addresses chosen for the next ``count`` requests.

    Servers marked ``down`` are never selected.  ``count`` must be a
    non-negative integer; ``0`` returns an empty list.  Raises
    :class:`ValueError` for an invalid ``count``, invalid server entries, or
    when ``count`` is positive but no server is available.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"count must be an integer, got {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must not be negative, got {count}")
    checked = _validate_servers(servers)
    active = [server for server in checked if not server.down]
    if count == 0:
        return []
    if not active:
        raise ValueError("no available servers: all servers are marked down or the list is empty")
    total = sum(server.weight for server in active)
    current = [0] * len(active)
    chosen: list[str] = []
    for _ in range(count):
        for index, server in enumerate(active):
            current[index] += server.weight
        best = 0
        for index in range(1, len(active)):
            if current[index] > current[best]:
                best = index
        current[best] -= total
        chosen.append(active[best].address)
    return chosen
