"""Build a file-lock conflict matrix for concurrently running swarm cards.

A :class:`LockCard` names a unit of agent work, the ``target_files`` it is
expected to edit and the ``allowed_paths`` (files, directories or globs) it
may write.  Its lock scope is the union of the two.
:func:`build_conflict_matrix` compares every pair of cards and reports, for
each pair that cannot safely run at the same time:

* ``shared_targets`` -- target files named by both cards;
* ``overlaps`` -- every other pair of scope entries that may cover a common
  file, such as two intersecting globs or a directory holding a target.

Path and glob rules are those of :mod:`repo_ready.disjoint_path_guard`, so the
check is conservative: it may over-report but does not miss a collision.  Every
entry is relative to the root of one repository, and the same rules apply to
Graded cards in a public repo or a private repo.  Run one matrix per repository.

A card with an empty lock scope is rejected, because reporting it as free of
conflicts would be unsafe.  The result depends only on the cards, never on
input order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from repo_ready.disjoint_path_guard import (
    PathGuardError,
    WorkPacket,
    find_collisions,
    normalize_path,
)


class LockConflictError(ValueError):
    """Raised for malformed cards, duplicate ids or unknown card ids."""


@dataclass(frozen=True)
class LockCard:
    """One concurrent card and the paths it locks.

    Path fields are normalized to sorted, de-duplicated repository-relative
    POSIX paths.  Invalid values raise :class:`LockConflictError`.
    """

    card_id: str
    target_files: tuple[str, ...] = ()
    allowed_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        card_id = self.card_id
        if (
            not isinstance(card_id, str)
            or not card_id.strip()
            or not card_id.isprintable()
        ):
            raise LockConflictError("card_id must be a non-empty printable string")
        for name in ("target_files", "allowed_paths"):
            object.__setattr__(self, name, self._normalized_paths(name))
        if not self.lock_scope:
            raise LockConflictError(
                f"card {card_id!r}: target_files and allowed_paths are both empty"
            )

    @property
    def lock_scope(self) -> tuple[str, ...]:
        """Sorted union of ``target_files`` and ``allowed_paths``."""
        return tuple(sorted(set(self.target_files) | set(self.allowed_paths)))

    def _normalized_paths(self, name: str) -> tuple[str, ...]:
        value = getattr(self, name)
        error = f"card {self.card_id!r}: {name} must be a sequence of strings"
        if isinstance(value, (str, bytes)):
            raise LockConflictError(error)
        try:
            items = tuple(value)
        except TypeError:
            raise LockConflictError(error) from None
        try:
            return tuple(sorted({normalize_path(item) for item in items}))
        except PathGuardError as exc:
            raise LockConflictError(f"card {self.card_id!r}: {name}: {exc}") from None


@dataclass(frozen=True)
class LockConflict:
    """Why two cards cannot run at the same time.

    ``card_a`` sorts before ``card_b``.  Each item of ``overlaps`` is a
    ``(path_a, path_b)`` pair taken from the respective card's lock scope.
    """

    card_a: str
    card_b: str
    shared_targets: tuple[str, ...] = ()
    overlaps: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "card_a": self.card_a,
            "card_b": self.card_b,
            "overlaps": [list(pair) for pair in self.overlaps],
            "shared_targets": list(self.shared_targets),
        }


@dataclass(frozen=True)
class ConflictMatrix:
    """Pairwise lock conflicts between cards, in sorted card-id order."""

    card_ids: tuple[str, ...]
    conflicts: tuple[LockConflict, ...]

    @property
    def is_conflict_free(self) -> bool:
        return not self.conflicts

    @property
    def rows(self) -> tuple[tuple[bool, ...], ...]:
        """Symmetric boolean matrix indexed like ``card_ids``.

        The diagonal is ``False``: a card never conflicts with itself.
        """
        pairs = {(c.card_a, c.card_b) for c in self.conflicts}
        return tuple(
            tuple((a, b) in pairs or (b, a) in pairs for b in self.card_ids)
            for a in self.card_ids
        )

    def conflicts_with(self, card_id: str) -> tuple[str, ...]:
        """Return the sorted ids of the cards that conflict with ``card_id``."""
        if card_id not in self.card_ids:
            raise LockConflictError(f"unknown card id: {card_id!r}")
        others = {c.card_b for c in self.conflicts if c.card_a == card_id}
        others.update(c.card_a for c in self.conflicts if c.card_b == card_id)
        return tuple(sorted(others))

    def to_dict(self) -> dict[str, object]:
        return {
            "card_ids": list(self.card_ids),
            "conflict_free": self.is_conflict_free,
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
            "matrix": [list(row) for row in self.rows],
        }

    def to_markdown(self) -> str:
        """Render the matrix (``X`` marks a conflict) and its evidence."""
        lines = ["# File lock conflict matrix", ""]
        if not self.card_ids:
            lines.append("No cards to compare.")
        else:
            names = [_cell(card_id) for card_id in self.card_ids]
            lines.append(f"| card | {' | '.join(names)} |")
            lines.append("| --- |" + " --- |" * len(names))
            for name, row in zip(names, self.rows):
                marks = " | ".join("X" if hit else "." for hit in row)
                lines.append(f"| {name} | {marks} |")
            lines.append("")
            if self.is_conflict_free:
                lines.append("No lock conflicts.")
            else:
                lines.extend(["## Conflicts", ""])
                for conflict in self.conflicts:
                    pair = f"{_cell(conflict.card_a)} / {_cell(conflict.card_b)}"
                    lines.extend(
                        f"- {pair}: shared target {_cell(path)}"
                        for path in conflict.shared_targets
                    )
                    lines.extend(
                        f"- {pair}: overlap {_cell(path_a)} <-> {_cell(path_b)}"
                        for path_a, path_b in conflict.overlaps
                    )
        lines.extend(["", "The Ormas team"])
        return "\n".join(lines) + "\n"


def build_conflict_matrix(cards: Iterable[LockCard]) -> ConflictMatrix:
    """Return the :class:`ConflictMatrix` for ``cards``.

    Raises :class:`LockConflictError` for non-:class:`LockCard` items or
    duplicate card ids.
    """
    by_id: dict[str, LockCard] = {}
    for card in cards:
        if not isinstance(card, LockCard):
            raise LockConflictError(f"expected LockCard, got {type(card).__name__}")
        if card.card_id in by_id:
            raise LockConflictError(f"duplicate card id: {card.card_id!r}")
        by_id[card.card_id] = card

    packets = [WorkPacket(card.card_id, card.lock_scope) for card in by_id.values()]
    shared: dict[tuple[str, str], list[str]] = {}
    overlaps: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for hit in find_collisions(packets):
        pair = (hit.packet_a, hit.packet_b)
        if (
            hit.path_a == hit.path_b
            and hit.path_a in by_id[hit.packet_a].target_files
            and hit.path_b in by_id[hit.packet_b].target_files
        ):
            shared.setdefault(pair, []).append(hit.path_a)
        else:
            overlaps.setdefault(pair, []).append((hit.path_a, hit.path_b))

    conflicts = tuple(
        LockConflict(
            *pair,
            shared_targets=tuple(shared.get(pair, ())),
            overlaps=tuple(overlaps.get(pair, ())),
        )
        for pair in sorted(shared.keys() | overlaps.keys())
    )
    return ConflictMatrix(card_ids=tuple(sorted(by_id)), conflicts=conflicts)


def _cell(text: str) -> str:
    # Paths may contain characters that would break a Markdown table or line.
    escaped = "".join(
        char if char.isprintable() else repr(char)[1:-1] for char in text
    )
    return escaped.replace("|", "\\|")
