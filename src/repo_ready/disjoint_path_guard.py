"""Pre-launch guard that parallel work packets own strictly disjoint paths.

A :class:`WorkPacket` names a unit of agent work and the repository paths it
may edit (``allowed_paths``).  Before packets are launched in parallel,
:func:`find_collisions` reports every pair of entries from different packets
that could touch the same file, and :func:`assert_disjoint` raises
:class:`PathCollisionError` if there is any.

Every entry grants its whole subtree: ``src/pkg`` covers ``src/pkg/a.py``.
Entries may be glob patterns matched one path segment at a time (``*``, ``?``
and ``[...]`` never cross ``/``), and a segment that is exactly ``**`` matches
zero or more segments.  ``"."`` is the repository root and covers everything.
When two glob segments are compared the check is conservative: they are
reported as overlapping unless their literal prefixes or suffixes prove that
no name can match both, so the guard may over-report but never misses a
collision.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import PurePosixPath, PureWindowsPath

_GLOB_CHARS = frozenset("*?[")
_GLOB_END_CHARS = frozenset("*?]")
_RECURSIVE = "**"
_ROOT = "."


class PathGuardError(ValueError):
    """Raised for malformed packets or paths."""


class PathCollisionError(PathGuardError):
    """Raised by :func:`assert_disjoint` when packets share paths."""

    def __init__(self, collisions: tuple[PathCollision, ...]) -> None:
        self.collisions = collisions
        lines = [f"{len(collisions)} path collision(s) between work packets:"]
        lines.extend(f"  {collision.describe()}" for collision in collisions)
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class WorkPacket:
    """A unit of parallel work and the paths it may edit.

    ``allowed_paths`` are normalized to sorted, de-duplicated POSIX paths at
    construction time; invalid values raise :class:`PathGuardError`.
    """

    packet_id: str
    allowed_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.packet_id, str) or not self.packet_id.strip():
            raise PathGuardError("packet_id must be a non-empty string")
        if isinstance(self.allowed_paths, str):
            raise PathGuardError(
                f"packet {self.packet_id!r}: allowed_paths must be a sequence of strings"
            )
        try:
            paths = tuple(self.allowed_paths)
        except TypeError:
            raise PathGuardError(
                f"packet {self.packet_id!r}: allowed_paths must be a sequence of strings"
            ) from None
        normalized = {normalize_path(path) for path in paths}
        object.__setattr__(self, "allowed_paths", tuple(sorted(normalized)))


@dataclass(frozen=True, order=True)
class PathCollision:
    """Two entries from different packets that may cover the same file.

    ``kind`` is ``"identical"`` for equal entries, ``"prefix"`` when one
    literal entry is an ancestor directory of the other, and ``"glob"`` when
    the overlap involves a pattern.  ``packet_a`` sorts before ``packet_b``.
    """

    packet_a: str
    path_a: str
    packet_b: str
    path_b: str
    kind: str

    def describe(self) -> str:
        return (
            f"{self.packet_a}:{self.path_a} <-> {self.packet_b}:{self.path_b}"
            f" ({self.kind})"
        )


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Backslashes become ``/``, ``.`` and empty components are dropped and the
    repository root is returned as ``"."``.  Raises :class:`PathGuardError`
    for non-strings, empty strings, absolute paths and ``..`` components.
    """
    if not isinstance(path, str):
        raise PathGuardError(f"path must be a string, got {type(path).__name__}")
    text = path.strip().replace("\\", "/")
    if not text:
        raise PathGuardError("path must be a non-empty string")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise PathGuardError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise PathGuardError(f"path must not escape the repository: {path!r}")
    return "/".join(parts) or _ROOT


def paths_overlap(a: str, b: str) -> bool:
    """Return whether entries ``a`` and ``b`` may cover a common file."""
    return _overlap(_segments(normalize_path(a)), _segments(normalize_path(b)))


def find_collisions(packets: Iterable[WorkPacket]) -> tuple[PathCollision, ...]:
    """Return every cross-packet overlap, sorted; ``()`` means disjoint.

    Raises :class:`PathGuardError` for non-:class:`WorkPacket` items or
    duplicate packet ids.  The result is independent of input order.
    """
    by_id: dict[str, WorkPacket] = {}
    for packet in packets:
        if not isinstance(packet, WorkPacket):
            raise PathGuardError(
                f"expected WorkPacket, got {type(packet).__name__}"
            )
        if packet.packet_id in by_id:
            raise PathGuardError(f"duplicate packet id: {packet.packet_id!r}")
        by_id[packet.packet_id] = packet

    ordered = [by_id[packet_id] for packet_id in sorted(by_id)]
    collisions = []
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            for path_a in first.allowed_paths:
                for path_b in second.allowed_paths:
                    segments_a, segments_b = _segments(path_a), _segments(path_b)
                    if _overlap(segments_a, segments_b):
                        collisions.append(
                            PathCollision(
                                first.packet_id,
                                path_a,
                                second.packet_id,
                                path_b,
                                _kind(path_a, path_b),
                            )
                        )
    return tuple(sorted(collisions))


def assert_disjoint(packets: Iterable[WorkPacket]) -> None:
    """Raise :class:`PathCollisionError` unless all packets are disjoint."""
    collisions = find_collisions(packets)
    if collisions:
        raise PathCollisionError(collisions)


def _segments(path: str) -> tuple[str, ...]:
    # Every entry grants its subtree, modelled as an implicit trailing "**".
    parts = () if path == _ROOT else tuple(path.split("/"))
    return (*parts, _RECURSIVE)


def _is_glob(segment: str) -> bool:
    return any(char in _GLOB_CHARS for char in segment)


def _kind(a: str, b: str) -> str:
    if a == b:
        return "identical"
    if _is_glob(a) or _is_glob(b):
        return "glob"
    return "prefix"


def _literal_prefix(segment: str) -> str:
    for index, char in enumerate(segment):
        if char in _GLOB_CHARS:
            return segment[:index]
    return segment


def _literal_suffix(segment: str) -> str:
    for index in range(len(segment) - 1, -1, -1):
        if segment[index] in _GLOB_END_CHARS:
            return segment[index + 1 :]
    return segment


def _segments_compatible(a: str, b: str) -> bool:
    """Return whether some single path segment may match both ``a`` and ``b``."""
    a_glob, b_glob = _is_glob(a), _is_glob(b)
    if not a_glob and not b_glob:
        return a == b
    if not a_glob:
        return fnmatchcase(a, b)
    if not b_glob:
        return fnmatchcase(b, a)
    prefix_a, prefix_b = _literal_prefix(a), _literal_prefix(b)
    suffix_a, suffix_b = _literal_suffix(a), _literal_suffix(b)
    prefixes_agree = prefix_a.startswith(prefix_b) or prefix_b.startswith(prefix_a)
    suffixes_agree = suffix_a.endswith(suffix_b) or suffix_b.endswith(suffix_a)
    return prefixes_agree and suffixes_agree


@lru_cache(maxsize=4096)
def _overlap(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Return whether some concrete path matches both segment patterns."""
    seen: set[tuple[int, int]] = set()
    stack = [(0, 0)]
    while stack:
        state = stack.pop()
        if state in seen:
            continue
        seen.add(state)
        i, j = state
        if i == len(a) and j == len(b):
            return True
        a_rec = i < len(a) and a[i] == _RECURSIVE
        b_rec = j < len(b) and b[j] == _RECURSIVE
        # "**" may match zero segments.
        if a_rec:
            stack.append((i + 1, j))
        if b_rec:
            stack.append((i, j + 1))
        if i == len(a) or j == len(b):
            continue
        # Consume one concrete segment matched by both sides.
        if a_rec and not b_rec:
            stack.append((i, j + 1))
        elif b_rec and not a_rec:
            stack.append((i + 1, j))
        elif not a_rec and not b_rec and _segments_compatible(a[i], b[j]):
            stack.append((i + 1, j + 1))
    return False
