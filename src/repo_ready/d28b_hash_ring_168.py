"""Deterministic consistent-hash ring with virtual nodes and rebalance diffs (d28b-168).

Stdlib only.  Points on the ring come from SHA-256, so placement is stable
across processes and platforms.  Ties between equal points are broken by
(node name, virtual index), so ordering is fully deterministic.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

MAX_VNODES = 10_000
MAX_WEIGHT = 1_000


class HashRingError(ValueError):
    """Raised for malformed ring inputs."""


@dataclass(frozen=True)
class Node:
    """A ring member; ``weight`` multiplies its virtual node count."""

    name: str
    weight: int = 1


@dataclass(frozen=True)
class RebalanceDiff:
    """Key movements between two rings."""

    moved: tuple[tuple[str, str, str], ...]  # (key, old_node, new_node), sorted by key
    unchanged: int
    total: int

    @property
    def moved_ratio(self) -> float:
        return len(self.moved) / self.total if self.total else 0.0


def _check_str(value: object, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise HashRingError(f"{what} must be a non-empty string")
    return value


def hash_point(text: str) -> int:
    """Return the 64-bit ring position of ``text``."""
    _check_str(text, "hash input")
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HashRingError("hash input is not valid unicode text") from exc
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


class HashRing:
    """Immutable ring built from nodes."""

    def __init__(self, nodes: Iterable[Node | str], vnodes: int = 100) -> None:
        if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Iterable):
            raise HashRingError("nodes must be an iterable of Node or str")
        if isinstance(vnodes, bool) or not isinstance(vnodes, int):
            raise HashRingError("vnodes must be an int")
        if not 1 <= vnodes <= MAX_VNODES:
            raise HashRingError(f"vnodes must be between 1 and {MAX_VNODES}")
        members: dict[str, Node] = {}
        for item in nodes:
            node = Node(item) if isinstance(item, str) else item
            if not isinstance(node, Node):
                raise HashRingError("nodes must be Node or str entries")
            _check_str(node.name, "node name")
            if isinstance(node.weight, bool) or not isinstance(node.weight, int):
                raise HashRingError("node weight must be an int")
            if not 1 <= node.weight <= MAX_WEIGHT:
                raise HashRingError(f"node weight must be between 1 and {MAX_WEIGHT}")
            if node.name in members:
                raise HashRingError(f"duplicate node: {node.name!r}")
            members[node.name] = node
        self.vnodes = vnodes
        self.nodes: tuple[Node, ...] = tuple(sorted(members.values(), key=lambda n: n.name))
        entries = sorted(
            (hash_point(f"{n.name}#{i}"), n.name, i)
            for n in self.nodes
            for i in range(vnodes * n.weight)
        )
        self._points = [e[0] for e in entries]
        self._owners = [e[1] for e in entries]

    def __len__(self) -> int:
        return len(self.nodes)

    def lookup(self, key: str) -> str:
        """Return the node owning ``key``."""
        return self.lookup_n(key, 1)[0]

    def lookup_n(self, key: str, count: int) -> tuple[str, ...]:
        """Return ``count`` distinct nodes in clockwise preference order."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise HashRingError("count must be a positive int")
        if not self.nodes:
            raise HashRingError("ring is empty")
        if count > len(self.nodes):
            raise HashRingError("count exceeds number of nodes")
        start = bisect.bisect_left(self._points, hash_point(key))
        found: list[str] = []
        size = len(self._points)
        for offset in range(size):
            owner = self._owners[(start + offset) % size]
            if owner not in found:
                found.append(owner)
                if len(found) == count:
                    break
        return tuple(found)

    def assign(self, keys: Iterable[str]) -> dict[str, str]:
        """Map each key to its owner, ordered by key."""
        if isinstance(keys, (str, bytes)):
            raise HashRingError("keys must be an iterable of str")
        unique = sorted(set(keys))
        return {k: self.lookup(k) for k in unique}


def rebalance_diff(old: HashRing, new: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Compare placement of ``keys`` between two rings (duplicates counted once)."""
    if not isinstance(old, HashRing) or not isinstance(new, HashRing):
        raise HashRingError("old and new must be HashRing instances")
    if isinstance(keys, (str, bytes)):
        raise HashRingError("keys must be an iterable of str")
    unique = sorted(set(keys))
    if not unique:
        return RebalanceDiff((), 0, 0)
    if not len(old) or not len(new):
        raise HashRingError("cannot diff against an empty ring")
    before = old.assign(unique)
    after = new.assign(unique)
    moved = tuple((k, before[k], after[k]) for k in before if before[k] != after[k])
    return RebalanceDiff(moved, len(before) - len(moved), len(before))
