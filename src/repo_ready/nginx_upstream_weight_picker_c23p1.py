"""Parse nginx-style weighted server lists and pick servers deterministically.

Pure standard library.  Nothing is resolved, connected to or read from disk.

:func:`parse_server_list` accepts ``server`` directives, either bare or inside
one ``upstream NAME { ... }`` block::

    server a.example:80 weight=5;
    server b.example:80;
    server c.example:80 down;
    server d.example:80 backup;

``#`` comments are ignored, as are the ``keepalive*`` and ``zone`` directives,
which do not change which server is picked.  Other directives (including other
balancing methods such as ``least_conn``) and unknown server parameters are
rejected.  The ``max_conns``, ``max_fails``, ``fail_timeout``, ``slow_start``,
``route``, ``service``, ``resolve`` and ``drain`` parameters are accepted and
ignored: no runtime state is simulated.

:func:`pick_servers` applies nginx's smooth weighted round-robin.  For every
pick each available server's current weight grows by its weight, the server
with the highest current weight is chosen (the earliest listed wins a tie) and
the total available weight is subtracted from it.  Servers marked ``down`` in
the list or named in the ``down`` argument are never picked.  ``backup``
servers are picked only when no primary server is available.

Invalid input raises :class:`UpstreamError`, a :class:`ValueError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_COMMENT = re.compile(r"(?<![^\s;{}])#[^\n]*")
_BLOCK = re.compile(r"\s*upstream\s+[^\s{};]+\s*\{([^{}]*)\}\s*")
_POSITIVE_INT = re.compile(r"[1-9][0-9]{0,8}")
_IGNORED_DIRECTIVES = frozenset(
    {"keepalive", "keepalive_requests", "keepalive_time", "keepalive_timeout", "zone"}
)
_IGNORED_FLAGS = frozenset({"resolve", "drain"})
_IGNORED_KEYS = frozenset(
    {"max_conns", "max_fails", "fail_timeout", "slow_start", "route", "service"}
)


class UpstreamError(ValueError):
    """Raised for a malformed server list or invalid selection arguments."""


@dataclass(frozen=True)
class Server:
    """One upstream server."""

    address: str
    weight: int = 1
    down: bool = False
    backup: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.address, str) or not self.address:
            raise UpstreamError("server address must be a non-empty string")
        if type(self.weight) is not int or self.weight < 1:
            raise UpstreamError(f"weight must be a positive integer: {self.weight!r}")


def parse_server_list(text: str) -> tuple[Server, ...]:
    """Parse ``text`` into servers, preserving the listed order."""
    if not isinstance(text, str):
        raise UpstreamError("server list must be a string")
    body = _COMMENT.sub("", text)
    block = _BLOCK.fullmatch(body)
    if block:
        body = block.group(1)
    if "{" in body or "}" in body:
        raise UpstreamError("expected at most one well-formed upstream block")

    *statements, trailing = body.split(";")
    if trailing.strip():
        raise UpstreamError(f"missing ';' after: {trailing.strip()!r}")

    servers: list[Server] = []
    for statement in statements:
        tokens = statement.split()
        if not tokens:
            raise UpstreamError("empty directive: unexpected ';'")
        if tokens[0] in _IGNORED_DIRECTIVES:
            continue
        if tokens[0] != "server":
            raise UpstreamError(f"unsupported directive: {tokens[0]!r}")
        servers.append(_parse_server(tokens[1:]))

    if not servers:
        raise UpstreamError("server list contains no servers")
    return tuple(servers)


def _parse_server(tokens: list[str]) -> Server:
    if not tokens or "=" in tokens[0]:
        raise UpstreamError("server directive is missing an address")
    address, *parameters = tokens
    weight = 1
    down = backup = False
    seen: set[str] = set()
    for parameter in parameters:
        key, separator, value = parameter.partition("=")
        if key in seen:
            raise UpstreamError(f"duplicate parameter {key!r} for {address!r}")
        seen.add(key)
        if key == "weight" and separator:
            if not _POSITIVE_INT.fullmatch(value):
                raise UpstreamError(f"invalid weight for {address!r}: {value!r}")
            weight = int(value)
        elif parameter == "down":
            down = True
        elif parameter == "backup":
            backup = True
        elif not (parameter in _IGNORED_FLAGS or (key in _IGNORED_KEYS and value)):
            raise UpstreamError(f"invalid parameter for {address!r}: {parameter!r}")
    return Server(address, weight, down, backup)


def pick_servers(
    servers: Sequence[Server], count: int, down: Iterable[str] = ()
) -> list[str]:
    """Return the addresses of ``count`` consecutive picks.

    Each call starts from a fresh rotation, so equal arguments give equal
    results.  ``down`` lists additional addresses to treat as marked down;
    every entry must match a listed server.  Raises :class:`UpstreamError` if
    ``count`` is positive and no server is available.
    """
    if type(count) is not int or count < 0:
        raise UpstreamError(f"count must be a non-negative integer: {count!r}")
    if isinstance(down, str):
        raise UpstreamError("down must be a collection of addresses, not a string")
    marked = set(down)
    unknown = marked - {server.address for server in servers}
    if unknown:
        names = ", ".join(sorted(map(repr, unknown)))
        raise UpstreamError(f"unknown marked-down server: {names}")
    if count == 0:
        return []

    up = [s for s in servers if not s.down and s.address not in marked]
    pool = [s for s in up if not s.backup] or up
    if not pool:
        raise UpstreamError("no available server: all are marked down")

    total = sum(server.weight for server in pool)
    current = [0] * len(pool)
    picks: list[str] = []
    for _ in range(count):
        for index, server in enumerate(pool):
            current[index] += server.weight
        # max() returns the first maximum, so ties go to the earliest server.
        best = max(range(len(pool)), key=current.__getitem__)
        current[best] -= total
        picks.append(pool[best].address)
    return picks
