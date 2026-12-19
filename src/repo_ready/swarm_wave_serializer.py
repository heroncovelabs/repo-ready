"""Validate and serialize Verified Swarm Execution wave plans.

A :class:`SwarmTaskSpec` describes one unit of agent work: the wave it runs
in, the ``target_files`` it is expected to edit, the ``allowed_paths`` it may
write, the ``immutable_paths`` it must not touch and the
``verification_commands`` that prove it done.  Tasks in the same wave run in
parallel, so their write scopes (``target_files`` plus ``allowed_paths``) must
be file-disjoint; :func:`validate_disjoint_wave` raises
:class:`SwarmWaveConflictError` when they are not.  Overlap is decided by
:mod:`repo_ready.disjoint_path_guard`, so glob and directory entries are
checked conservatively.

:func:`serialize_wave_jsonl` emits one canonical JSON object per task, ordered
by ``(wave, task_id)``, and returns a :class:`SwarmWaveManifest` holding the
JSONL text together with a SHA-256 digest of the whole plan and of each wave.
The output depends only on the task specs, never on input order.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass

from repo_ready.disjoint_path_guard import (
    PathCollision,
    PathGuardError,
    WorkPacket,
    find_collisions,
    normalize_path,
    paths_overlap,
)


class SwarmWaveError(ValueError):
    """Raised for malformed task specs or wave plans."""


class SwarmWaveConflictError(SwarmWaveError):
    """Raised when tasks in the same wave have overlapping write scopes."""

    def __init__(self, conflicts: tuple[tuple[int, PathCollision], ...]) -> None:
        self.conflicts = conflicts
        lines = [f"{len(conflicts)} overlapping write scope(s) within a wave:"]
        lines.extend(
            f"  wave {wave}: {collision.describe()}" for wave, collision in conflicts
        )
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class SwarmTaskSpec:
    """One task of a swarm wave plan.

    Path fields are normalized to sorted, de-duplicated repository-relative
    POSIX paths; ``verification_commands`` keep their order.  Invalid values
    raise :class:`SwarmWaveError`.
    """

    task_id: str
    target_files: tuple[str, ...]
    verification_commands: tuple[str, ...]
    allowed_paths: tuple[str, ...] = ()
    immutable_paths: tuple[str, ...] = ()
    wave: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise SwarmWaveError("task_id must be a non-empty string")
        if isinstance(self.wave, bool) or not isinstance(self.wave, int) or self.wave < 0:
            raise SwarmWaveError(
                f"task {self.task_id!r}: wave must be a non-negative integer"
            )
        for name in ("target_files", "allowed_paths", "immutable_paths"):
            object.__setattr__(self, name, self._normalized_paths(name))
        if not self.target_files:
            raise SwarmWaveError(f"task {self.task_id!r}: target_files must not be empty")

        commands = self._strings("verification_commands")
        if not commands or any(not command.strip() for command in commands):
            raise SwarmWaveError(
                f"task {self.task_id!r}: verification_commands must be non-empty strings"
            )
        object.__setattr__(self, "verification_commands", commands)

        for path in self.write_scope:
            for immutable in self.immutable_paths:
                if paths_overlap(path, immutable):
                    raise SwarmWaveError(
                        f"task {self.task_id!r}: write path {path!r}"
                        f" overlaps immutable path {immutable!r}"
                    )

    @property
    def write_scope(self) -> tuple[str, ...]:
        """Sorted union of ``target_files`` and ``allowed_paths``."""
        return tuple(sorted(set(self.target_files) | set(self.allowed_paths)))

    def to_dict(self) -> dict[str, object]:
        return {
            "allowed_paths": list(self.allowed_paths),
            "immutable_paths": list(self.immutable_paths),
            "target_files": list(self.target_files),
            "task_id": self.task_id,
            "verification_commands": list(self.verification_commands),
            "wave": self.wave,
        }

    def _strings(self, name: str) -> tuple[str, ...]:
        value = getattr(self, name)
        error = SwarmWaveError(
            f"task {self.task_id!r}: {name} must be a sequence of strings"
        )
        if isinstance(value, str):
            raise error
        try:
            items = tuple(value)
        except TypeError:
            raise error from None
        if not all(isinstance(item, str) for item in items):
            raise error
        return items

    def _normalized_paths(self, name: str) -> tuple[str, ...]:
        try:
            normalized = {normalize_path(path) for path in self._strings(name)}
        except PathGuardError as exc:
            raise SwarmWaveError(f"task {self.task_id!r}: {name}: {exc}") from None
        return tuple(sorted(normalized))


@dataclass(frozen=True)
class SwarmWaveManifest:
    """Canonical JSONL serialization of a wave plan and its SHA-256 digests.

    ``digest`` covers the whole ``jsonl`` text; ``wave_digests`` pairs each
    wave number, ascending, with the digest of that wave's lines.
    """

    jsonl: str
    digest: str
    wave_digests: tuple[tuple[int, str], ...]
    task_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "digest": self.digest,
            "task_count": self.task_count,
            "wave_digests": {str(wave): digest for wave, digest in self.wave_digests},
        }


def validate_disjoint_wave(tasks: Iterable[SwarmTaskSpec]) -> tuple[SwarmTaskSpec, ...]:
    """Return ``tasks`` sorted by ``(wave, task_id)`` after validating the plan.

    Raises :class:`SwarmWaveError` for non-:class:`SwarmTaskSpec` items,
    duplicate task ids or an empty plan, and :class:`SwarmWaveConflictError`
    when two tasks of the same wave have overlapping write scopes.
    """
    by_id: dict[str, SwarmTaskSpec] = {}
    for task in tasks:
        if not isinstance(task, SwarmTaskSpec):
            raise SwarmWaveError(f"expected SwarmTaskSpec, got {type(task).__name__}")
        if task.task_id in by_id:
            raise SwarmWaveError(f"duplicate task id: {task.task_id!r}")
        by_id[task.task_id] = task
    if not by_id:
        raise SwarmWaveError("wave plan must contain at least one task")

    ordered = tuple(sorted(by_id.values(), key=lambda task: (task.wave, task.task_id)))
    conflicts = []
    for wave in sorted({task.wave for task in ordered}):
        packets = [
            WorkPacket(task.task_id, task.write_scope)
            for task in ordered
            if task.wave == wave
        ]
        conflicts.extend((wave, collision) for collision in find_collisions(packets))
    if conflicts:
        raise SwarmWaveConflictError(tuple(conflicts))
    return ordered


def serialize_wave_jsonl(tasks: Iterable[SwarmTaskSpec]) -> SwarmWaveManifest:
    """Validate ``tasks`` and return their canonical JSONL manifest."""
    ordered = validate_disjoint_wave(tasks)
    lines_by_wave: dict[int, list[str]] = {}
    for task in ordered:
        line = json.dumps(
            task.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        lines_by_wave.setdefault(task.wave, []).append(line + "\n")

    jsonl = "".join(line for lines in lines_by_wave.values() for line in lines)
    wave_digests = tuple(
        (wave, _sha256("".join(lines))) for wave, lines in lines_by_wave.items()
    )
    return SwarmWaveManifest(
        jsonl=jsonl,
        digest=_sha256(jsonl),
        wave_digests=wave_digests,
        task_count=len(ordered),
    )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
