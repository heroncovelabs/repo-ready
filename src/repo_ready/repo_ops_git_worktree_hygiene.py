"""Find detached, stale or dirty temporary worktrees in a git porcelain listing.

:func:`parse_worktree_porcelain` reads the output of
``git worktree list --porcelain`` (newline separated, or NUL separated as
produced by ``--porcelain -z``) into :class:`WorktreeEntry` records.  Each
record starts with a ``worktree <path>`` line and is followed by the
attributes ``HEAD <sha>``, ``branch <ref>``, ``detached``, ``bare``,
``locked [reason]`` and ``prunable [reason]``; records are separated by a
blank line.  Malformed listings raise ``ValueError`` naming the offending line.

:func:`audit_worktree_hygiene` classifies every linked worktree (the first
record is the main worktree and is never flagged):

* ``detached`` -- the worktree has no branch checked out,
* ``stale`` -- git reports it as ``prunable`` (its directory is gone),
* ``dirty`` -- its path is in the caller-supplied ``dirty_paths``, for example
  the worktrees whose ``git status --porcelain`` output is non-empty.

A worktree is temporary when its path matches one of ``temp_patterns``
(case-sensitive :func:`fnmatch.fnmatchcase` globs).  Temporary worktrees with
at least one issue are reported in :attr:`WorktreeHygieneReport.flagged`.
The same rules apply to a public repo and a private repo checkout.
Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "DEFAULT_TEMP_PATTERNS",
    "ISSUES",
    "WorktreeEntry",
    "WorktreeFinding",
    "WorktreeHygieneReport",
    "audit_worktree_hygiene",
    "parse_worktree_porcelain",
]

DEFAULT_TEMP_PATTERNS: tuple[str, ...] = (
    "/tmp/*",
    "/var/tmp/*",
    "*/.worktrees/*",
    "*/tmp-*",
    "*/tmp_*",
)

# Issue names in the order they are reported.
ISSUES: tuple[str, ...] = ("detached", "stale", "dirty")

_SHA_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_FLAG_KEYS = frozenset({"detached", "bare"})
_REASON_KEYS = frozenset({"locked", "prunable"})


@dataclass(frozen=True)
class WorktreeEntry:
    """One record of ``git worktree list --porcelain``.

    ``locked`` and ``prunable`` hold the reason text (possibly empty) when the
    attribute is present and ``None`` otherwise.
    """

    path: str
    head: str | None = None
    branch: str | None = None
    detached: bool = False
    bare: bool = False
    locked: str | None = None
    prunable: str | None = None


@dataclass(frozen=True)
class WorktreeFinding:
    """Hygiene classification of one linked worktree."""

    path: str
    temporary: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {"path": self.path, "temporary": self.temporary, "issues": list(self.issues)}


@dataclass(frozen=True)
class WorktreeHygieneReport:
    """Findings for every linked worktree, in listing order."""

    main_path: str
    findings: tuple[WorktreeFinding, ...]

    @property
    def flagged(self) -> tuple[WorktreeFinding, ...]:
        """Temporary worktrees that are detached, stale or dirty."""
        return tuple(f for f in self.findings if f.temporary and f.issues)

    @property
    def ok(self) -> bool:
        return not self.flagged

    def to_dict(self) -> dict[str, object]:
        return {
            "main_path": self.main_path,
            "ok": self.ok,
            "flagged": [f.path for f in self.flagged],
            "findings": [f.to_dict() for f in self.findings],
        }


def _split_records(text: str) -> list[list[tuple[int, str]]]:
    """Group numbered, non-blank fields into records separated by blank fields."""
    fields = text.split("\0") if "\0" in text else text.splitlines()
    records: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    for number, field in enumerate(fields, start=1):
        if field.strip():
            current.append((number, field))
        elif current:
            records.append(current)
            current = []
    if current:
        records.append(current)
    return records


def _parse_record(record: list[tuple[int, str]]) -> WorktreeEntry:
    number, first = record[0]
    key, _, path = first.partition(" ")
    if key != "worktree":
        raise ValueError(f"line {number}: expected 'worktree <path>', got {first!r}")
    if not path.strip():
        raise ValueError(f"line {number}: worktree path is empty")

    values: dict[str, str] = {}
    for number, field in record[1:]:
        key, sep, value = field.partition(" ")
        if key == "worktree":
            raise ValueError(f"line {number}: missing blank line before {field!r}")
        if key in values:
            raise ValueError(f"line {number}: duplicate {key!r} attribute")
        if key == "HEAD":
            if not _SHA_RE.fullmatch(value):
                raise ValueError(f"line {number}: invalid HEAD object id {value!r}")
        elif key == "branch":
            if not value.startswith("refs/") or value == "refs/":
                raise ValueError(f"line {number}: invalid branch ref {value!r}")
        elif key in _FLAG_KEYS:
            if sep:
                raise ValueError(f"line {number}: {key!r} takes no value")
        elif key not in _REASON_KEYS:
            raise ValueError(f"line {number}: unknown attribute {field!r}")
        values[key] = value

    start = record[0][0]
    if "bare" in values:
        if values.keys() - {"bare", "locked", "prunable"}:
            raise ValueError(f"line {start}: bare worktree {path!r} must not have HEAD, branch or detached")
    else:
        if "HEAD" not in values:
            raise ValueError(f"line {start}: worktree {path!r} has no HEAD")
        if ("branch" in values) == ("detached" in values):
            raise ValueError(f"line {start}: worktree {path!r} needs exactly one of branch or detached")

    return WorktreeEntry(
        path=path,
        head=values.get("HEAD"),
        branch=values.get("branch"),
        detached="detached" in values,
        bare="bare" in values,
        locked=values.get("locked"),
        prunable=values.get("prunable"),
    )


def parse_worktree_porcelain(text: str) -> tuple[WorktreeEntry, ...]:
    """Parse ``git worktree list --porcelain`` output into entries.

    Raises ``TypeError`` for non-string input and ``ValueError`` for an empty
    listing, malformed records or duplicate worktree paths.
    """
    if not isinstance(text, str):
        raise TypeError(f"porcelain listing must be a str, got {type(text).__name__}")
    entries = tuple(_parse_record(record) for record in _split_records(text))
    if not entries:
        raise ValueError("porcelain listing contains no worktrees")
    seen: set[str] = set()
    for entry in entries:
        if entry.path in seen:
            raise ValueError(f"duplicate worktree path {entry.path!r}")
        seen.add(entry.path)
    return entries


def _string_tuple(values: Iterable[str], name: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError(f"{name} must be an iterable of str, not a single str")
    items = tuple(values)
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"{name} entries must be str, got {type(item).__name__}")
    return items


def audit_worktree_hygiene(
    text: str,
    *,
    dirty_paths: Iterable[str] = (),
    temp_patterns: Sequence[str] = DEFAULT_TEMP_PATTERNS,
) -> WorktreeHygieneReport:
    """Classify the linked worktrees of a porcelain listing.

    ``dirty_paths`` must only name worktrees present in the listing, otherwise
    ``ValueError`` is raised; ``temp_patterns`` must be non-empty strings.
    """
    entries = parse_worktree_porcelain(text)
    dirty = set(_string_tuple(dirty_paths, "dirty_paths"))
    patterns = _string_tuple(temp_patterns, "temp_patterns")
    if any(not pattern for pattern in patterns):
        raise ValueError("temp_patterns entries must be non-empty")
    unknown = sorted(dirty - {entry.path for entry in entries})
    if unknown:
        raise ValueError(f"dirty_paths not in listing: {', '.join(unknown)}")

    findings: list[WorktreeFinding] = []
    for entry in entries[1:]:
        present = {
            "detached": entry.detached,
            "stale": entry.prunable is not None,
            "dirty": entry.path in dirty,
        }
        findings.append(
            WorktreeFinding(
                path=entry.path,
                temporary=any(fnmatchcase(entry.path, pattern) for pattern in patterns),
                issues=tuple(issue for issue in ISSUES if present[issue]),
            )
        )
    return WorktreeHygieneReport(main_path=entries[0].path, findings=tuple(findings))
