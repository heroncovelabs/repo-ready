"""Parse nginx-style weighted upstream server lists and pick servers in turn.

Input
-----
:func:`parse_upstream` reads the ``server`` directives of an nginx
``upstream`` block::

    server 10.0.0.1:8080 weight=5;
    server 10.0.0.2:8080 weight=1 down;   # marked down, never selected
    server 10.0.0.3:8080 backup;          # accepted, not treated specially

Only ``weight`` and ``down`` affect selection.  Other documented parameters
(``backup``, ``max_fails``, ``fail_timeout``, ``max_conns``, ``slow_start``,
``resolve``, ``route``, ``service``) are accepted and ignored.  Comments start
with ``#`` and run to the end of the line.  Anything else raises
``ValueError``.

Selection
---------
:class:`SmoothWeightedPicker` implements nginx's smooth weighted round-robin.
On every pick each live server's current weight grows by its configured
weight; the server with the highest current weight (first one wins ties) is
chosen and its current weight drops by the total weight of all live servers.
Over ``sum(weights)`` picks every server is chosen exactly ``weight`` times,
and the picks are spread out rather than bunched together.  The output is
fully deterministic for a given server order.

Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "SmoothWeightedPicker",
    "UpstreamServer",
    "parse_upstream",
    "smooth_weighted_sequence",
]

_IGNORED_PARAMS = frozenset({
    "backup",
    "max_conns",
    "max_fails",
    "fail_timeout",
    "slow_start",
    "resolve",
    "route",
    "service",
})
_FORBIDDEN_ADDRESS_CHARS = frozenset(" \t;{}#")


@dataclass(frozen=True)
class UpstreamServer:
    """One ``server`` entry from an upstream block.

    ``address`` is the host and port as written.  ``weight`` is a positive
    integer and defaults to 1.  ``down`` servers are kept for reporting but
    are never selected.
    """

    address: str
    weight: int = 1
    down: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.address, str) or not self.address:
            raise ValueError("server address must be a non-empty string")
        if any(ch in _FORBIDDEN_ADDRESS_CHARS for ch in self.address):
            raise ValueError(f"invalid server address: {self.address!r}")
        if isinstance(self.weight, bool) or not isinstance(self.weight, int):
            raise TypeError(f"weight must be an int, got {type(self.weight).__name__}")
        if self.weight < 1:
            raise ValueError(f"weight must be at least 1, got {self.weight}")
        if not isinstance(self.down, bool):
            raise TypeError(f"down must be a bool, got {type(self.down).__name__}")


def _strip_comments(text: str) -> str:
    lines = (line.split("#", 1)[0] for line in text.splitlines())
    return "\n".join(lines)


def _parse_weight(raw: str) -> int:
    digits = raw.strip()
    if not digits.isdigit():
        raise ValueError(f"weight must be a positive integer, got {raw!r}")
    weight = int(digits)
    if weight < 1:
        raise ValueError(f"weight must be at least 1, got {raw!r}")
    return weight


def _parse_statement(statement: str) -> UpstreamServer:
    tokens = statement.split()
    if not tokens or tokens[0] != "server":
        raise ValueError(f"expected a 'server' directive, got {statement.strip()!r}")
    if len(tokens) < 2:
        raise ValueError("server directive is missing an address")
    address = tokens[1]
    weight = 1
    down = False
    seen_weight = False
    for param in tokens[2:]:
        if param == "down":
            down = True
        elif param.startswith("weight="):
            if seen_weight:
                raise ValueError(f"duplicate weight parameter for {address!r}")
            weight = _parse_weight(param[len("weight="):])
            seen_weight = True
        elif param.split("=", 1)[0] in _IGNORED_PARAMS:
            continue
        else:
            raise ValueError(f"unknown server parameter for {address!r}: {param!r}")
    return UpstreamServer(address=address, weight=weight, down=down)


def parse_upstream(text: str) -> list[UpstreamServer]:
    """Return the servers declared in ``text`` in source order.

    Statements are separated by ``;``.  Blank input yields an empty list.
    Raises ``TypeError`` for non-string input and ``ValueError`` for any
    directive that is not a well-formed ``server`` line.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    servers: list[UpstreamServer] = []
    for statement in _strip_comments(text).split(";"):
        if not statement.strip():
            continue
        servers.append(_parse_statement(statement))
    return servers


class SmoothWeightedPicker:
    """Deterministic smooth weighted round-robin over the live servers.

    Servers marked ``down`` are excluded.  Construction raises ``ValueError``
    if no live server remains, and ``TypeError`` for non-:class:`UpstreamServer`
    items.  Server addresses must be unique.
    """

    def __init__(self, servers: Iterable[UpstreamServer]) -> None:
        live: list[UpstreamServer] = []
        for server in servers:
            if not isinstance(server, UpstreamServer):
                raise TypeError(
                    f"servers must be UpstreamServer instances, got {type(server).__name__}"
                )
            if not server.down:
                live.append(server)
        if not live:
            raise ValueError("no live servers available")
        addresses = [server.address for server in live]
        if len(set(addresses)) != len(addresses):
            raise ValueError("duplicate live server addresses are not allowed")
        self._addresses: tuple[str, ...] = tuple(addresses)
        self._weights: tuple[int, ...] = tuple(server.weight for server in live)
        self._total: int = sum(self._weights)
        self._current: list[int] = [0] * len(live)

    @property
    def addresses(self) -> tuple[str, ...]:
        """Addresses of the live servers, in source order."""
        return self._addresses

    @property
    def cycle_length(self) -> int:
        """Number of picks after which the pattern repeats (sum of weights)."""
        return self._total

    def next_server(self) -> str:
        """Return the address selected for the next request."""
        best = 0
        for index, weight in enumerate(self._weights):
            self._current[index] += weight
            if self._current[index] > self._current[best]:
                best = index
        self._current[best] -= self._total
        return self._addresses[best]


def smooth_weighted_sequence(servers: Sequence[UpstreamServer], count: int) -> list[str]:
    """Return the first ``count`` picks for ``servers``.

    ``count`` must be a non-negative int.  Down servers are skipped as in
    :class:`SmoothWeightedPicker`.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, got {type(count).__name__}")
    if count < 0:
        raise ValueError("count must not be negative")
    picker = SmoothWeightedPicker(servers)
    return [picker.next_server() for _ in range(count)]
