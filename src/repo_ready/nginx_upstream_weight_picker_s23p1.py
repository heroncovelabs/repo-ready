"""Parse nginx-style weighted upstream server lists and pick servers smoothly.

Pure standard library.  :func:`parse_upstream_servers` reads ``server``
directives in the nginx ``upstream`` block syntax::

    server 10.0.0.1:8080 weight=5;
    server 10.0.0.2:8080 down;          # marked down, never picked
    server 10.0.0.3:8080 weight=2 down; # comments start with '#'

Each directive yields an :class:`UpstreamServer`.  ``weight`` defaults to 1
and must be a positive integer; ``down`` marks a server as unavailable.

:func:`smooth_weighted_sequence` applies the nginx smooth weighted
round-robin algorithm to the servers that are not marked down.  Each step
adds every weight to its running counter, picks the highest counter (the
earliest listed server wins ties), and subtracts the total weight from the
winner.  The result is deterministic and spreads picks evenly, e.g. weights
5, 1, 1 give ``a a b a c a a``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_WEIGHT",
    "UpstreamServer",
    "parse_upstream_servers",
    "smooth_weighted_sequence",
]

DEFAULT_WEIGHT = 1
_WEIGHT_PREFIX = "weight="


@dataclass(frozen=True)
class UpstreamServer:
    """One upstream ``server`` entry; ``weight`` is positive, ``down`` excludes it."""

    address: str
    weight: int = DEFAULT_WEIGHT
    down: bool = False


def _parse_weight(value: str, lineno: int) -> int:
    if not value or not (value.isascii() and value.isdigit()):
        raise ValueError(f"line {lineno}: weight must be a positive integer, got {value!r}")
    weight = int(value)
    if weight < 1:
        raise ValueError(f"line {lineno}: weight must be a positive integer, got {value!r}")
    return weight


def _parse_line(line: str, lineno: int) -> UpstreamServer:
    if not line.endswith(";"):
        raise ValueError(f"line {lineno}: directive must end with ';'")
    parts = line[:-1].split()
    if not parts or parts[0] != "server":
        raise ValueError(f"line {lineno}: expected a 'server' directive")
    if len(parts) < 2:
        raise ValueError(f"line {lineno}: server address is missing")
    address = parts[1]
    weight: int | None = None
    down = False
    for option in parts[2:]:
        if option == "down":
            if down:
                raise ValueError(f"line {lineno}: duplicate 'down' option")
            down = True
        elif option.startswith(_WEIGHT_PREFIX):
            if weight is not None:
                raise ValueError(f"line {lineno}: duplicate 'weight' option")
            weight = _parse_weight(option[len(_WEIGHT_PREFIX) :], lineno)
        else:
            raise ValueError(f"line {lineno}: unknown server option {option!r}")
    return UpstreamServer(
        address=address,
        weight=DEFAULT_WEIGHT if weight is None else weight,
        down=down,
    )


def parse_upstream_servers(text: str) -> list[UpstreamServer]:
    """Return the ``server`` entries of ``text`` in file order.

    Blank lines and ``#`` comments are ignored.  Raises :class:`ValueError`
    with the line number for a missing ``;``, a non-``server`` directive, a
    missing address, an unknown option, a duplicated option, or a weight that
    is not a positive integer.  Empty input yields an empty list.
    """
    servers: list[UpstreamServer] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        servers.append(_parse_line(line, lineno))
    return servers


def smooth_weighted_sequence(servers: Iterable[UpstreamServer], count: int) -> list[str]:
    """Return the addresses of the next ``count`` smooth weighted picks.

    Servers marked ``down`` are skipped.  ``count`` must be a non-negative
    integer; ``0`` returns an empty list.  Raises :class:`ValueError` for an
    invalid ``count``, a non-positive weight, or when ``count`` is positive
    but no server is available.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"count must be a non-negative integer, got {count!r}")
    if count < 0:
        raise ValueError(f"count must be a non-negative integer, got {count!r}")
    active: Sequence[UpstreamServer] = [s for s in servers if not s.down]
    for server in active:
        if isinstance(server.weight, bool) or not isinstance(server.weight, int) or server.weight < 1:
            raise ValueError(f"weight of {server.address!r} must be a positive integer")
    if count == 0:
        return []
    if not active:
        raise ValueError("no upstream servers are available (all marked down or none listed)")

    total = sum(server.weight for server in active)
    current = [0] * len(active)
    picks: list[str] = []
    for _ in range(count):
        for i, server in enumerate(active):
            current[i] += server.weight
        best = 0
        for i in range(1, len(active)):
            if current[i] > current[best]:
                best = i
        current[best] -= total
        picks.append(active[best].address)
    return picks
