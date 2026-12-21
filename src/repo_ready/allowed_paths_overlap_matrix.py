"""Overlap matrix of ``allowed_paths`` write targets across a Graded batch.

A :class:`GradedPacket` names one unit of Graded work, the repository it
writes to (``"public repo"`` or ``"private repo"``) and the paths it may edit
(``allowed_paths``).  :func:`build_overlap_matrix` compares every pair of
packets in a batch and returns an :class:`OverlapMatrix` whose cells count the
conflicting write targets between two packets; :func:`assert_no_conflicts`
raises :class:`ConflictingWriteTargetsError` unless every cell is zero.

Path semantics follow :mod:`repo_ready.disjoint_path_guard`: each entry grants
its whole subtree, glob segments are supported and the comparison may
over-report but never misses an overlap.  Packets writing to different
repositories never conflict.  Results are independent of input order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from repo_ready.disjoint_path_guard import PathGuardError, normalize_path, paths_overlap

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
REPO_KINDS = (PUBLIC_REPO, PRIVATE_REPO)

_DIAGONAL = "-"


class OverlapMatrixError(ValueError):
    """Raised for malformed Graded packets or batches."""


class ConflictingWriteTargetsError(OverlapMatrixError):
    """Raised by :func:`assert_no_conflicts` when packets share write targets."""

    def __init__(self, matrix: OverlapMatrix) -> None:
        self.matrix = matrix
        lines = [
            f"{len(matrix.conflicts)} conflicting write target(s) in Graded batch:"
        ]
        lines.extend(f"  {conflict.describe()}" for conflict in matrix.conflicts)
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class GradedPacket:
    """A Graded work packet and the write targets it is allowed to edit.

    ``allowed_paths`` are normalized to sorted, de-duplicated POSIX paths at
    construction time.  Invalid ids, repositories or paths, and packets
    without any write target, raise :class:`OverlapMatrixError`.
    """

    packet_id: str
    allowed_paths: tuple[str, ...]
    repo: str = PUBLIC_REPO

    def __post_init__(self) -> None:
        if not isinstance(self.packet_id, str) or not self.packet_id.strip():
            raise OverlapMatrixError("packet_id must be a non-empty string")
        if self.packet_id != self.packet_id.strip():
            raise OverlapMatrixError(
                f"packet_id must not have surrounding whitespace: {self.packet_id!r}"
            )
        if self.repo not in REPO_KINDS:
            raise OverlapMatrixError(
                f"packet {self.packet_id!r}: repo must be one of {REPO_KINDS}, "
                f"got {self.repo!r}"
            )
        if isinstance(self.allowed_paths, (str, bytes)):
            raise OverlapMatrixError(
                f"packet {self.packet_id!r}: allowed_paths must be a sequence of strings"
            )
        try:
            paths = tuple(self.allowed_paths)
        except TypeError:
            raise OverlapMatrixError(
                f"packet {self.packet_id!r}: allowed_paths must be a sequence of strings"
            ) from None
        if not paths:
            raise OverlapMatrixError(
                f"packet {self.packet_id!r}: allowed_paths must not be empty"
            )
        try:
            normalized = {normalize_path(path) for path in paths}
        except PathGuardError as error:
            raise OverlapMatrixError(f"packet {self.packet_id!r}: {error}") from None
        object.__setattr__(self, "allowed_paths", tuple(sorted(normalized)))


@dataclass(frozen=True, order=True)
class WriteConflict:
    """Two write targets from different packets that may cover the same file.

    ``packet_a`` sorts before ``packet_b``; both write to ``repo``.
    """

    packet_a: str
    path_a: str
    packet_b: str
    path_b: str
    repo: str

    def describe(self) -> str:
        return (
            f"{self.packet_a}:{self.path_a} <-> {self.packet_b}:{self.path_b}"
            f" ({self.repo})"
        )


@dataclass(frozen=True)
class OverlapMatrix:
    """Pairwise conflict counts for a Graded batch.

    ``packet_ids`` are sorted and ``conflicts`` holds every sorted
    :class:`WriteConflict`; cell ``(a, b)`` counts the conflicts between
    packets ``a`` and ``b``.
    """

    packet_ids: tuple[str, ...]
    conflicts: tuple[WriteConflict, ...]

    @property
    def is_clean(self) -> bool:
        """Whether the batch has zero conflicting write targets."""
        return not self.conflicts

    def count(self, packet_a: str, packet_b: str) -> int:
        """Return the number of conflicts between two packets (``0`` on the diagonal)."""
        for packet_id in (packet_a, packet_b):
            if packet_id not in self.packet_ids:
                raise OverlapMatrixError(f"unknown packet id: {packet_id!r}")
        pair = {packet_a, packet_b}
        if len(pair) == 1:
            return 0
        return sum(
            1 for conflict in self.conflicts if {conflict.packet_a, conflict.packet_b} == pair
        )

    def rows(self) -> tuple[tuple[int, ...], ...]:
        """Return the symmetric matrix of counts, ordered like ``packet_ids``."""
        return tuple(
            tuple(self.count(row, column) for column in self.packet_ids)
            for row in self.packet_ids
        )

    def render(self) -> str:
        """Return the matrix as an aligned plain-text table."""
        header = ("packet", *self.packet_ids)
        table = [header]
        for packet_id, counts in zip(self.packet_ids, self.rows()):
            cells = [
                _DIAGONAL if column == packet_id else str(value)
                for column, value in zip(self.packet_ids, counts)
            ]
            table.append((packet_id, *cells))
        widths = [max(len(row[index]) for row in table) for index in range(len(header))]
        return "\n".join(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
            for row in table
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary of the matrix."""
        return {
            "clean": self.is_clean,
            "packets": list(self.packet_ids),
            "matrix": [list(row) for row in self.rows()],
            "conflicts": [
                {
                    "packet_a": conflict.packet_a,
                    "path_a": conflict.path_a,
                    "packet_b": conflict.packet_b,
                    "path_b": conflict.path_b,
                    "repo": conflict.repo,
                }
                for conflict in self.conflicts
            ],
        }


def build_overlap_matrix(packets: Iterable[GradedPacket]) -> OverlapMatrix:
    """Return the :class:`OverlapMatrix` for a batch of Graded packets.

    Raises :class:`OverlapMatrixError` for non-:class:`GradedPacket` items or
    duplicate packet ids.  An empty batch yields an empty, clean matrix.
    """
    by_id: dict[str, GradedPacket] = {}
    for packet in packets:
        if not isinstance(packet, GradedPacket):
            raise OverlapMatrixError(
                f"expected GradedPacket, got {type(packet).__name__}"
            )
        if packet.packet_id in by_id:
            raise OverlapMatrixError(f"duplicate packet id: {packet.packet_id!r}")
        by_id[packet.packet_id] = packet

    ordered = [by_id[packet_id] for packet_id in sorted(by_id)]
    conflicts = []
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            if first.repo != second.repo:
                continue
            for path_a in first.allowed_paths:
                for path_b in second.allowed_paths:
                    if paths_overlap(path_a, path_b):
                        conflicts.append(
                            WriteConflict(
                                first.packet_id,
                                path_a,
                                second.packet_id,
                                path_b,
                                first.repo,
                            )
                        )
    return OverlapMatrix(tuple(sorted(by_id)), tuple(sorted(conflicts)))


def assert_no_conflicts(packets: Iterable[GradedPacket]) -> OverlapMatrix:
    """Return the clean matrix or raise :class:`ConflictingWriteTargetsError`."""
    matrix = build_overlap_matrix(packets)
    if not matrix.is_clean:
        raise ConflictingWriteTargetsError(matrix)
    return matrix
