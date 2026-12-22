"""Parse nginx ``upstream`` server lists and pick backends deterministically.

The module understands the ``server`` directives of an nginx ``upstream``
block::

    upstream app {
        server 10.0.0.1:8080 weight=5;
        server 10.0.0.2:8080 weight=1 max_fails=3;
        server 10.0.0.3:8080 down;
        server 10.0.0.4:8080 backup;
    }

Selection uses the classic *smooth weighted round-robin* algorithm: every
eligible server accumulates its weight on each pick, the server with the
largest current weight wins, and the winner's current weight is reduced by the
total weight of the eligible set.  The result is a deterministic, evenly
spread sequence that repeats with period ``sum(weights) / gcd(weights)``.

Servers marked ``down`` (or ``disabled``) are excluded from selection, as are
``backup`` servers while at least one primary server is eligible.  All
functions are pure: the same input always yields the same output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from math import gcd
from typing import Final

__all__ = [
    "DEFAULT_WEIGHT",
    "UpstreamServer",
    "WeightPicker",
    "parse_server_line",
    "parse_upstream_servers",
    "select_servers",
    "smooth_weighted_sequence",
]

DEFAULT_WEIGHT: Final[int] = 1

_UPSTREAM_RE = re.compile(r"^\s*upstream\s+(?P<name>[^\s{]+)\s*\{", re.IGNORECASE)
_SERVER_RE = re.compile(r"^\s*server\s+(?P<rest>[^;\s].*?)\s*;?\s*$", re.IGNORECASE)
_WEIGHT_RE = re.compile(r"^weight=(?P<value>[+-]?\d+)$", re.IGNORECASE)
_MAX_FAILS_RE = re.compile(r"^max_fails=(?P<value>[+-]?\d+)$", re.IGNORECASE)
_FAIL_TIMEOUT_RE = re.compile(r"^fail_timeout=(?P<value>[^\s]+)$", re.IGNORECASE)
_FLAG_TOKENS: Final[frozenset[str]] = frozenset({"down", "backup", "disabled"})


@dataclass(frozen=True)
class UpstreamServer:
    """One parsed ``server`` directive of an nginx upstream block."""

    address: str
    weight: int = DEFAULT_WEIGHT
    down: bool = False
    backup: bool = False
    max_fails: int | None = None
    fail_timeout: str | None = None
    params: tuple[str, ...] = field(default=())

    @property
    def eligible(self) -> bool:
        """True when the server may receive traffic (not marked down)."""
        return not self.down

    def sort_key(self) -> tuple[str, int, bool, bool]:
        """Deterministic ordering key for reporting."""
        return (self.address, self.weight, self.down, self.backup)


def parse_server_line(line: str) -> UpstreamServer:
    """Parse a single ``server ...;`` directive.

    Raises :class:`ValueError` for malformed directives (missing address,
    non-positive or non-integer weight, unknown ``key=value`` parameters) and
    :class:`TypeError` when ``line`` is not a string.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a string")
    match = _SERVER_RE.match(line)
    if match is None:
        raise ValueError(f"not a server directive: {line!r}")
    tokens = match.group("rest").split()
    if not tokens:
        raise ValueError(f"server directive without address: {line!r}")

    address = tokens[0]
    weight = DEFAULT_WEIGHT
    down = False
    backup = False
    max_fails: int | None = None
    fail_timeout: str | None = None
    extras: list[str] = []

    for token in tokens[1:]:
        lowered = token.lower()
        if lowered in _FLAG_TOKENS:
            if lowered == "down" or lowered == "disabled":
                down = True
            else:
                backup = True
            continue
        weight_match = _WEIGHT_RE.match(token)
        if weight_match is not None:
            weight = int(weight_match.group("value"))
            if weight <= 0:
                raise ValueError(f"weight must be positive: {token!r}")
            continue
        max_fails_match = _MAX_FAILS_RE.match(token)
        if max_fails_match is not None:
            max_fails = int(max_fails_match.group("value"))
            if max_fails < 0:
                raise ValueError(f"max_fails must be non-negative: {token!r}")
            continue
        fail_timeout_match = _FAIL_TIMEOUT_RE.match(token)
        if fail_timeout_match is not None:
            fail_timeout = fail_timeout_match.group("value")
            continue
        if "=" in token:
            raise ValueError(f"unsupported server parameter: {token!r}")
        extras.append(token)

    return UpstreamServer(
        address=address,
        weight=weight,
        down=down,
        backup=backup,
        max_fails=max_fails,
        fail_timeout=fail_timeout,
        params=tuple(extras),
    )


def parse_upstream_servers(text: str) -> tuple[UpstreamServer, ...]:
    """Parse every ``server`` directive found in ``text``.

    ``upstream`` blocks are tracked so that ``server`` directives outside a
    block are ignored; a block that is never closed is still parsed.  Comments
    (``#`` to end of line) and blank lines are skipped.  The returned tuple
    preserves source order.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    servers: list[UpstreamServer] = []
    depth = 0
    for raw_line in text.splitlines():
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        if depth == 0:
            if _UPSTREAM_RE.match(line):
                depth = 1
            continue
        if line.startswith("}"):
            depth = 0
            continue
        if _SERVER_RE.match(line):
            servers.append(parse_server_line(line))
    return tuple(servers)


def smooth_weighted_sequence(
    servers: Sequence[UpstreamServer],
    count: int,
) -> tuple[str, ...]:
    """Return ``count`` smooth weighted round-robin picks.

    Only eligible servers participate: ``down`` servers are always excluded
    and ``backup`` servers are used only when no primary server is eligible.
    Raises :class:`ValueError` when ``count`` is negative or when no server is
    eligible, and :class:`TypeError` for non-integer ``count``.
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer")
    if count < 0:
        raise ValueError("count must be non-negative")
    if count == 0:
        return ()

    candidates = _eligible_servers(servers)
    if not candidates:
        raise ValueError("no eligible servers to select from")

    weights = [server.weight for server in candidates]
    total = sum(weights)
    current = [0] * len(candidates)
    picks: list[str] = []
    for _ in range(count):
        for index, weight in enumerate(weights):
            current[index] += weight
        best = 0
        for index in range(1, len(candidates)):
            if current[index] > current[best]:
                best = index
        current[best] -= total
        picks.append(candidates[best].address)
    return tuple(picks)


def select_servers(
    servers: Sequence[UpstreamServer],
    count: int,
) -> tuple[str, ...]:
    """Alias of :func:`smooth_weighted_sequence` for readability."""
    return smooth_weighted_sequence(servers, count)


class WeightPicker:
    """Stateful smooth weighted round-robin picker.

    The picker keeps the running current weights between calls, so successive
    :meth:`pick` calls continue the same deterministic sequence as
    :func:`smooth_weighted_sequence`.  :meth:`reset` restores the initial state.
    """

    def __init__(self, servers: Iterable[UpstreamServer]) -> None:
        if isinstance(servers, (str, bytes)):
            raise TypeError("servers must be an iterable of UpstreamServer")
        materialized = tuple(servers)
        for server in materialized:
            if not isinstance(server, UpstreamServer):
                raise TypeError("servers must contain UpstreamServer instances")
        self._servers: tuple[UpstreamServer, ...] = materialized
        self._candidates: tuple[UpstreamServer, ...] = _eligible_servers(materialized)
        self._weights: tuple[int, ...] = tuple(s.weight for s in self._candidates)
        self._total: int = sum(self._weights)
        self._current: list[int] = [0] * len(self._candidates)

    @property
    def servers(self) -> tuple[UpstreamServer, ...]:
        """All configured servers, in source order."""
        return self._servers

    @property
    def candidates(self) -> tuple[UpstreamServer, ...]:
        """Servers eligible for selection, in source order."""
        return self._candidates

    @property
    def period(self) -> int:
        """Length of the repeating selection cycle (0 when nothing is eligible)."""
        if not self._weights:
            return 0
        divisor = 0
        for weight in self._weights:
            divisor = gcd(divisor, weight)
        return self._total // divisor

    def reset(self) -> None:
        """Forget accumulated state so the sequence restarts."""
        self._current = [0] * len(self._candidates)

    def pick(self) -> str:
        """Return the next selected server address."""
        if not self._candidates:
            raise ValueError("no eligible servers to select from")
        for index, weight in enumerate(self._weights):
            self._current[index] += weight
        best = 0
        for index in range(1, len(self._candidates)):
            if self._current[index] > self._current[best]:
                best = index
        self._current[best] -= self._total
        return self._candidates[best].address

    def pick_many(self, count: int) -> tuple[str, ...]:
        """Return ``count`` consecutive picks."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be an integer")
        if count < 0:
            raise ValueError("count must be non-negative")
        return tuple(self.pick() for _ in range(count))


def _eligible_servers(
    servers: Sequence[UpstreamServer],
) -> tuple[UpstreamServer, ...]:
    if isinstance(servers, (str, bytes)):
        raise TypeError("servers must be a sequence of UpstreamServer")
    materialized = tuple(servers)
    for server in materialized:
        if not isinstance(server, UpstreamServer):
            raise TypeError("servers must contain UpstreamServer instances")
    primaries = tuple(s for s in materialized if s.eligible and not s.backup)
    if primaries:
        return primaries
    return tuple(s for s in materialized if s.eligible)


def _strip_comment(line: str) -> str:
    index = line.find("#")
    return line if index < 0 else line[:index]
