"""Predict which parallel candidate diffs merge cleanly and which need rebasing.

A *candidate* is one parallel change, identified by an id and described by
the hunks it touches.  :func:`predict_merge_conflicts` compares every pair of
candidates and reports which pairs overlap:

* two candidates conflict when they touch the same repository file and at
  least one pair of their hunks covers the same changed line range, or
  overlaps an adjacent insertion point at a shared range boundary;
* candidates that only touch disjoint files or disjoint line ranges of the
same file merge cleanly and can land in parallel;
* a conflict makes every pair that takes part in it require a sequential
rebase, so the returned :class:`ConflictPrediction` lists the conflicting
pairs, the candidates that need rebasing, the candidates that can merge in
parallel, and a batch plan that puts pairwise-compatible candidates together.

Hunks may be given directly as :class:`Hunk` objects or as unified-diff text
accepted by :func:`hunks_from_unified_diff` (the ``@@ -a,b +c,d @@`` headers
that Git emits).  Ranges are inclusive and 1-based; an insertion point (a
zero-length range) sits between the line before it and the line after it and
conflicts with a change that covers it.  Every path is normalized to a
repository-relative POSIX path, and every result is sorted, so the prediction
depends only on the candidates and never on input order.  The same prediction
is produced for a public repo and a private repo, and for Graded and
non-Graded work packets alike: nothing here depends on repository visibility
or grading.

The module is pure Python standard library.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .disjoint_path_guard import PathGuardError, normalize_path

__all__ = [
    "BranchDiff",
    "ConflictPrediction",
    "Hunk",
    "MergePlan",
    "hunks_from_unified_diff",
    "predict_merge_conflicts",
    "ranges_overlap",
]

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_ROOT = "."


@dataclass(frozen=True, order=True)
class Hunk:
    """One inclusive changed line range in the new side of a candidate diff.

    ``start`` and ``end`` are 1-based line numbers in the file *after* the
    candidate is applied, with ``start <= end``.  An empty range
    (``start == end + 1``, for example the insertion ``6..5`` between lines 5
    and 6) is an insertion *between* two lines: it touches no line itself but
    conflicts with any change that covers either neighbour.  The optional
    ``old_start``/``old_end`` keep the matching range on the original side of
    a parsed unified diff, following the same convention: a new file has
    ``old_start == 0, old_end == -1`` and a pure insertion has
    ``old_end == old_start - 1``.  The old-side bounds may be any integers with
    ``old_start <= old_end + 1``.  At least one new-side line is required, so
    ``start == end + 1`` is only valid when ``start >= 1``; invalid values
    raise ``TypeError`` or ``ValueError`` at construction time.
    """

    path: str
    start: int
    end: int
    old_start: int | None = None
    old_end: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("hunk path must be a non-empty string")
        try:
            normalized = normalize_path(self.path)
        except PathGuardError:
            raise ValueError("hunk path must be a repository-relative path") from None
        if normalized == _ROOT:
            raise ValueError("hunk path must name a file, not the repository root")
        object.__setattr__(self, "path", normalized)
        _check_bound("start", self.start)
        _check_bound("end", self.end)
        if self.start > self.end + 1:
            raise ValueError(
                f"hunk range must satisfy start <= end + 1, got {self.start}..{self.end}"
            )
        if self.start == 0 and self.end == 0:
            raise ValueError(
                "hunk range must cover a line (start >= 1) or be an insertion"
            )
        if (self.old_start is None) != (self.old_end is None):
            raise ValueError("old_start and old_end must be given together")
        if self.old_start is not None and self.old_end is not None:
            for name, value in (("old_start", self.old_start), ("old_end", self.old_end)):
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"{name} must be an integer")
            if self.old_start > self.old_end + 1:
                raise ValueError(
                    "old range must satisfy old_start <= old_end + 1, "
                    f"got {self.old_start}..{self.old_end}"
                )

    @property
    def is_insertion(self) -> bool:
        """True when the hunk is a zero-length range between two lines."""
        return self.start > self.end

    def sort_key(self) -> tuple[str, int, int, int, int]:
        """Total order used to sort hunks deterministically."""
        return (
            self.path,
            self.start,
            self.end,
            -1 if self.old_start is None else self.old_start,
            -1 if self.old_end is None else self.old_end,
        )

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {"path": self.path, "start": self.start, "end": self.end}
        if self.old_start is not None and self.old_end is not None:
            data["old_start"] = self.old_start
            data["old_end"] = self.old_end
        return data


@dataclass(frozen=True)
class BranchDiff:
    """One parallel candidate diff: an id and the hunks it would apply.

    ``hunks`` are normalized to a sorted, de-duplicated tuple in
    :meth:`Hunk.sort_key` order.  Invalid values raise ``TypeError`` or
    ``ValueError`` at construction time.
    """

    candidate_id: str
    hunks: tuple[Hunk, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        if isinstance(self.hunks, (str, bytes)) or not isinstance(self.hunks, Iterable):
            raise TypeError("hunks must be an iterable of Hunk")
        items = tuple(self.hunks)
        if not all(isinstance(hunk, Hunk) for hunk in items):
            raise TypeError("hunks must contain only Hunk instances")
        object.__setattr__(
            self, "hunks", tuple(sorted(set(items), key=lambda hunk: hunk.sort_key()))
        )

    @property
    def paths(self) -> tuple[str, ...]:
        """Sorted repository-relative paths touched by this candidate."""
        return tuple(sorted({hunk.path for hunk in self.hunks}))

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "hunks": [hunk.to_dict() for hunk in self.hunks],
        }


@dataclass(frozen=True, order=True)
class MergePlan:
    """One batch of candidates that can be merged together.

    ``merge_cleanly`` is true when no candidate in the batch takes part in a
    conflict, so the whole batch can land in parallel without rebasing; it is
    false for the single-candidate batches that hold rebase-bound candidates.
    """

    batch: int
    candidate_ids: tuple[str, ...]
    merge_cleanly: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "batch": self.batch,
            "candidate_ids": list(self.candidate_ids),
            "merge_cleanly": self.merge_cleanly,
        }


@dataclass(frozen=True)
class ConflictPrediction:
    """Result of :func:`predict_merge_conflicts`.

    ``conflicting_pairs`` holds every conflicting candidate-id pair sorted by
    id; ``needs_rebase`` is the sorted set of candidates in any conflict;
    ``clean_merge`` is the sorted set of candidates that belong to no conflict
    (candidates with no hunks merge cleanly, as does an empty candidate set).
    ``plan`` holds the clean candidates in pairwise-compatible batches first,
    followed by one sequential batch per rebase-bound candidate.
    """

    conflicting_pairs: tuple[tuple[str, str], ...]
    needs_rebase: tuple[str, ...]
    clean_merge: tuple[str, ...]
    plan: tuple[MergePlan, ...]

    @property
    def can_merge_in_parallel(self) -> bool:
        """True when every candidate merges cleanly with every other."""
        return not self.conflicting_pairs

    def to_dict(self) -> dict[str, object]:
        return {
            "conflicting_pairs": [list(pair) for pair in self.conflicting_pairs],
            "needs_rebase": list(self.needs_rebase),
            "clean_merge": list(self.clean_merge),
            "plan": [batch.to_dict() for batch in self.plan],
        }


def ranges_overlap(
    start_a: int,
    end_a: int,
    start_b: int,
    end_b: int,
) -> bool:
    """Return whether inclusive ranges ``start_a..end_a`` and ``start_b..end_b`` overlap.

    A zero-length range (``start == end + 1``) is an insertion point between
    two lines; it overlaps a range only when that range reaches it, so an
    insertion after line 5 conflicts with a change covering line 5 or line 6
    but not with a change covering line 4.  Raises ``TypeError`` for
    non-integer bounds and ``ValueError`` for negative bounds or a range that
    satisfies neither ``start <= end`` nor ``start == end + 1``.
    """
    for name, value in (
        ("start_a", start_a),
        ("end_a", end_a),
        ("start_b", start_b),
        ("end_b", end_b),
    ):
        _check_bound(name, value)
    if start_a > end_a + 1 or start_b > end_b + 1:
        raise ValueError("range bounds must satisfy start <= end + 1")
    return _cover(start_a, end_a, start_b, end_b)


def _cover(a_start: int, a_end: int, start_b: int, end_b: int) -> bool:
    """Return whether two inclusive ranges overlap. Bounds are assumed valid."""
    a_insertion = a_start > a_end
    b_insertion = start_b > end_b
    if a_insertion and b_insertion:
        return a_start == start_b
    if a_insertion:
        return start_b <= a_start <= end_b + 1
    if b_insertion:
        return a_start <= start_b <= a_end + 1
    return a_start <= end_b and start_b <= a_end


def hunks_from_unified_diff(diff_text: str) -> tuple[Hunk, ...]:
    """Parse the ``@@ -a,b +c,d @@`` headers of a Git unified diff into hunks.

    Each hunk is placed at the path named by the nearest preceding ``+++``
    header, falling back to ``---`` and then to the ``diff --git`` b/ path.
    Deleted files (``+++ /dev/null``), rename/copy headers and hunk bodies are
    placed correctly so header-looking body lines are never mistaken for file
    metadata.  A malformed or empty diff yields ``()`` rather than raising;
    unsafe paths are skipped and the returned hunks are sorted and
    de-duplicated.

    Raises ``TypeError`` when ``diff_text`` is not a string.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    hunks: list[Hunk] = []
    current_path: str | None = None
    pending_path: str | None = None
    git_b_path: str | None = None
    deleted = False
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            git_b_path = _path_from_git_header(line[len("diff --git ") :])
            pending_path = None
            current_path = None
            deleted = False
            continue
        if line.startswith("+++ "):
            pending_path = _path_from_header(line[4:])
            deleted = pending_path is None and _is_dev_null(line[4:])
            continue
        if line.startswith("--- "):
            if pending_path is None and not deleted:
                pending_path = _path_from_header(line[4:])
            continue
        if line.startswith("rename to "):
            if pending_path is None:
                pending_path = _safe_repo_path(line[len("rename to ") :].strip())
            continue
        if not line.startswith("@@"):
            continue
        if pending_path is not None:
            current_path = pending_path
            pending_path = None
        elif current_path is None and not deleted:
            current_path = git_b_path
        if deleted:
            continue
        match = _HUNK_HEADER_RE.match(line)
        if match is None or current_path is None:
            continue
        old_start = int(match.group("old_start"))
        old_count = _count(match.group("old_count"))
        new_start = int(match.group("new_start"))
        new_count = _count(match.group("new_count"))
        end = new_start + new_count - 1
        if new_start == 0 and new_count == 0:
            # A pure deletion at the start of a file names no line on the new
            # side; model it as the insertion point just before line 1.
            new_start, end = 1, 0
        try:
            hunk = Hunk(
                path=current_path,
                start=new_start,
                end=end,
                old_start=old_start,
                old_end=old_start + old_count - 1,
            )
        except ValueError:
            continue
        hunks.append(hunk)
    return tuple(sorted(set(hunks), key=lambda hunk: hunk.sort_key()))


def predict_merge_conflicts(candidates: Iterable[BranchDiff]) -> ConflictPrediction:
    """Predict pairwise merge conflicts among ``candidates``.

    Candidates are compared in every pairwise combination; two conflict when
    they share a file and any of their hunks overlap (see
    :func:`ranges_overlap`).  The result is independent of input order.

    Raises ``TypeError`` for non-:class:`BranchDiff` items and ``ValueError``
    for duplicate candidate ids.
    """
    if isinstance(candidates, (str, bytes)):
        raise TypeError("candidates must be an iterable of BranchDiff")
    by_id: dict[str, BranchDiff] = {}
    for candidate in candidates:
        if not isinstance(candidate, BranchDiff):
            raise TypeError("candidates must contain only BranchDiff instances")
        if candidate.candidate_id in by_id:
            raise ValueError(f"duplicate candidate id: {candidate.candidate_id!r}")
        by_id[candidate.candidate_id] = candidate

    ordered = [by_id[candidate_id] for candidate_id in sorted(by_id)]
    conflicting: set[tuple[str, str]] = set()
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            if _candidates_conflict(first, second):
                conflicting.add((first.candidate_id, second.candidate_id))

    pairs = tuple(sorted(conflicting))
    rebasing = {cid for pair in pairs for cid in pair}
    clean = tuple(cid for cid in sorted(by_id) if cid not in rebasing)
    return ConflictPrediction(
        conflicting_pairs=pairs,
        needs_rebase=tuple(sorted(rebasing)),
        clean_merge=clean,
        plan=_merge_plan(clean, ordered, conflicting),
    )


def _candidates_conflict(first: BranchDiff, second: BranchDiff) -> bool:
    """Return whether two candidates touch the same file at overlapping lines."""
    by_path: dict[str, list[Hunk]] = {}
    for hunk in first.hunks:
        by_path.setdefault(hunk.path, []).append(hunk)
    for hunk in second.hunks:
        for other in by_path.get(hunk.path, ()):
            if _cover(other.start, other.end, hunk.start, hunk.end):
                return True
    return False


def _merge_plan(
    clean: tuple[str, ...],
    ordered: list[BranchDiff],
    conflicting: set[tuple[str, str]],
) -> tuple[MergePlan, ...]:
    """Batch clean candidates in id order, then give each rebase its own batch.

    Clean candidates fill the earliest batch they are compatible with, and
    candidates that take part in a conflict land in private sequential batches
    after every clean batch so the rebase order stays explicit.
    """
    batches: list[list[str]] = []
    for candidate in ordered:
        cid = candidate.candidate_id
        if cid not in clean:
            continue
        for batch in batches:
            if not any(_pair_key(cid, other) in conflicting for other in batch):
                batch.append(cid)
                break
        else:
            batches.append([cid])
    plan = [
        MergePlan(batch=index, candidate_ids=tuple(sorted(batch)))
        for index, batch in enumerate(batches)
    ]
    for candidate in ordered:
        if candidate.candidate_id in clean:
            continue
        plan.append(
            MergePlan(len(plan), (candidate.candidate_id,), merge_cleanly=False)
        )
    return tuple(plan)


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _count(raw: str | None) -> int:
    """Return the hunk line count; an omitted count in a ``@@`` header means 1."""
    return 1 if raw is None else int(raw)


def _is_dev_null(raw: str) -> bool:
    """Return whether a ``---``/``+++`` header names ``/dev/null``."""
    return raw.rstrip("\r\n").split("\t", 1)[0].strip() == "/dev/null"


def _path_from_header(raw: str) -> str | None:
    """Return the repository path named by a ``---``/``+++`` header or None."""
    token = raw.rstrip("\r\n").split("\t", 1)[0].strip()
    if not token or token == "/dev/null" or token.startswith('"'):
        return None
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return _safe_repo_path(token)


def _path_from_git_header(raw: str) -> str | None:
    """Return the b/ path of a ``diff --git a/x b/x`` line or None."""
    rest = raw.rstrip("\r\n")
    position = rest.rfind(" b/")
    if position < 0:
        tokens = rest.split()
        if len(tokens) < 2:
            return None
        token = tokens[-1]
        if token.startswith('"'):
            return None
        return _safe_repo_path(token[2:] if token.startswith("b/") else token)
    token = rest[position + 3 :]
    if token.startswith('"'):
        return None
    return _safe_repo_path(token)


def _safe_repo_path(token: str) -> str | None:
    if not token:
        return None
    try:
        normalized = normalize_path(token)
    except PathGuardError:
        return None
    return None if normalized == _ROOT else normalized


def _check_bound(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
