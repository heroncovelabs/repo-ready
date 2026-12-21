"""Score how minimal a delivered task patch is.

A Graded job lists the files a delivery may change.  This module reads the
unified diff of a delivered patch for a public repo or private repo and
measures three things:

* **locality** -- the share of churned lines that land inside the allowed
  paths (``1.0`` means every changed line is in scope);
* **spread** -- how widely the touched files are scattered across
  directories, ``(directories - 1) / files`` (``0.0`` means one directory);
* **churn ratio** -- the share of churn that rewrites existing lines rather
  than purely adding or removing them, ``2 * min(added, removed) / churn``.

These combine into a deterministic ``0``-``100`` minimality score and a
verdict.  Everything is pure standard library and order-independent: file
entries are merged per path and reported sorted.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

LOCALITY_WEIGHT = 0.6
SPREAD_WEIGHT = 0.25
CHURN_WEIGHT = 0.15
MINIMAL_SCORE_THRESHOLD = 80.0

VERDICT_EMPTY = "empty"
VERDICT_OUT_OF_SCOPE = "out_of_scope"
VERDICT_MINIMAL = "minimal"
VERDICT_SPRAWLING = "sprawling"

_DEV_NULL = "/dev/null"
_DIFF_GIT_PREFIX = "diff --git "
_HUNK_RE = re.compile(r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@")


@dataclass(frozen=True)
class FileChurn:
    """Added and removed line counts for one touched file."""

    path: str
    added: int = 0
    removed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("path must be a non-empty string")
        object.__setattr__(self, "path", _safe_path(self.path))
        for name in ("added", "removed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")

    @property
    def churn(self) -> int:
        return self.added + self.removed


@dataclass(frozen=True)
class MinimalityReport:
    """Diff minimality metrics for one delivered patch."""

    files: tuple[FileChurn, ...]
    out_of_scope_paths: tuple[str, ...]
    touched_files: int
    touched_directories: int
    added_lines: int
    removed_lines: int
    locality: float
    spread: float
    churn_ratio: float
    score: float
    verdict: str

    def to_dict(self) -> dict[str, object]:
        return {
            "files": [
                {"path": item.path, "added": item.added, "removed": item.removed}
                for item in self.files
            ],
            "out_of_scope_paths": list(self.out_of_scope_paths),
            "touched_files": self.touched_files,
            "touched_directories": self.touched_directories,
            "added_lines": self.added_lines,
            "removed_lines": self.removed_lines,
            "locality": self.locality,
            "spread": self.spread,
            "churn_ratio": self.churn_ratio,
            "score": self.score,
            "verdict": self.verdict,
        }


def parse_patch_churn(diff_text: str) -> tuple[FileChurn, ...]:
    """Return per-file churn for a unified diff, sorted by path.

    Deleted files are attributed to their old path, renames and binary or
    mode-only changes count as touched files with zero line churn.  Raises
    ``TypeError`` for non-string input and ``ValueError`` for unsafe paths,
    hunks outside a file section, or truncated hunks.
    """
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")

    counts: dict[str, list[int]] = {}
    current: str | None = None
    old_path: str | None = None
    lines = diff_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(_DIFF_GIT_PREFIX):
            current = _diff_git_path(line[len(_DIFF_GIT_PREFIX) :])
            old_path = None
            counts.setdefault(current, [0, 0])
        elif line.startswith("--- "):
            old_path = _header_path(line[4:])
        elif line.startswith("+++ "):
            new_path = _header_path(line[4:])
            current = new_path if new_path is not None else old_path
            if current is None:
                raise ValueError("file header has no usable path")
            counts.setdefault(current, [0, 0])
        elif line.startswith("@@"):
            if current is None:
                raise ValueError(f"hunk outside a file section at line {index + 1}")
            index = _consume_hunk(lines, index, counts[current])
            continue
        index += 1

    return tuple(
        FileChurn(path, added, removed)
        for path, (added, removed) in sorted(counts.items())
    )


def score_file_churn(
    files: Iterable[FileChurn], allowed_paths: Iterable[str]
) -> MinimalityReport:
    """Score per-file churn against the paths a Graded job may change.

    ``allowed_paths`` holds repo-relative files, or directories written with
    a trailing ``/`` that allow everything beneath them.  Entries for the
    same path are merged.
    """
    allowed = _normalize_allowed(allowed_paths)
    merged: dict[str, list[int]] = {}
    for item in files:
        if not isinstance(item, FileChurn):
            raise TypeError("files must contain FileChurn entries")
        totals = merged.setdefault(item.path, [0, 0])
        totals[0] += item.added
        totals[1] += item.removed
    entries = tuple(
        FileChurn(path, added, removed) for path, (added, removed) in sorted(merged.items())
    )

    out_of_scope = tuple(item.path for item in entries if not _in_scope(item.path, allowed))
    added = sum(item.added for item in entries)
    removed = sum(item.removed for item in entries)
    churn = added + removed
    directories = len({posixpath.dirname(item.path) for item in entries})

    if not entries:
        return MinimalityReport(
            files=(),
            out_of_scope_paths=(),
            touched_files=0,
            touched_directories=0,
            added_lines=0,
            removed_lines=0,
            locality=1.0,
            spread=0.0,
            churn_ratio=0.0,
            score=0.0,
            verdict=VERDICT_EMPTY,
        )

    if churn:
        in_scope_churn = sum(item.churn for item in entries if item.path not in out_of_scope)
        locality = in_scope_churn / churn
    else:
        locality = (len(entries) - len(out_of_scope)) / len(entries)
    spread = (directories - 1) / len(entries)
    churn_ratio = 2 * min(added, removed) / churn if churn else 0.0
    score = 100 * (
        LOCALITY_WEIGHT * locality
        + SPREAD_WEIGHT * (1 - spread)
        + CHURN_WEIGHT * (1 - churn_ratio)
    )
    score = round(score, 2)

    if out_of_scope:
        verdict = VERDICT_OUT_OF_SCOPE
    elif score >= MINIMAL_SCORE_THRESHOLD:
        verdict = VERDICT_MINIMAL
    else:
        verdict = VERDICT_SPRAWLING

    return MinimalityReport(
        files=entries,
        out_of_scope_paths=out_of_scope,
        touched_files=len(entries),
        touched_directories=directories,
        added_lines=added,
        removed_lines=removed,
        locality=round(locality, 4),
        spread=round(spread, 4),
        churn_ratio=round(churn_ratio, 4),
        score=score,
        verdict=verdict,
    )


def score_patch(diff_text: str, allowed_paths: Iterable[str]) -> MinimalityReport:
    """Parse ``diff_text`` and score it against ``allowed_paths``."""
    return score_file_churn(parse_patch_churn(diff_text), allowed_paths)


def _consume_hunk(lines: list[str], index: int, totals: list[int]) -> int:
    """Count one hunk's added/removed lines; return the index past it."""
    match = _HUNK_RE.match(lines[index])
    if match is None:
        raise ValueError(f"malformed hunk header at line {index + 1}")
    old_remaining = int(match.group("old") or 1)
    new_remaining = int(match.group("new") or 1)
    index += 1
    while old_remaining > 0 or new_remaining > 0:
        if index >= len(lines):
            raise ValueError("truncated hunk at end of diff")
        line = lines[index]
        if line.startswith("\\"):
            index += 1
            continue
        if line.startswith("+"):
            totals[0] += 1
            new_remaining -= 1
        elif line.startswith("-"):
            totals[1] += 1
            old_remaining -= 1
        elif line.startswith(" ") or line == "":
            old_remaining -= 1
            new_remaining -= 1
        else:
            raise ValueError(f"truncated hunk at line {index + 1}")
        if old_remaining < 0 or new_remaining < 0:
            raise ValueError(f"hunk overruns its header at line {index + 1}")
        index += 1
    while index < len(lines) and lines[index].startswith("\\"):
        index += 1
    return index


def _diff_git_path(rest: str) -> str:
    """Return the new-side path from the text after ``diff --git``."""
    position = rest.rfind(" b/")
    if position < 0:
        raise ValueError(f"malformed diff --git header: {rest!r}")
    return _safe_path(rest[position + 3 :].rstrip())


def _header_path(raw: str) -> str | None:
    token = raw.split("\t", 1)[0].strip()
    if not token or token == _DEV_NULL:
        return None
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return _safe_path(token)


def _safe_path(path: str) -> str:
    normalized = repo_path(path.strip())
    if normalized in ("", "."):
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


def _normalize_allowed(allowed_paths: Iterable[str]) -> tuple[frozenset[str], tuple[str, ...]]:
    if isinstance(allowed_paths, str):
        raise TypeError("allowed_paths must be an iterable of paths, not a string")
    files: set[str] = set()
    directories: set[str] = set()
    for entry in allowed_paths:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("allowed_paths entries must be non-empty strings")
        if entry.rstrip().endswith("/"):
            directories.add(_safe_path(entry.rstrip().rstrip("/")) + "/")
        else:
            files.add(_safe_path(entry))
    return frozenset(files), tuple(sorted(directories))


def _in_scope(path: str, allowed: tuple[frozenset[str], tuple[str, ...]]) -> bool:
    files, directories = allowed
    return path in files or path.startswith(directories)
