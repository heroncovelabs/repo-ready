"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the colon
or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages that do not
follow the convention are kept as non-conventional commits rather than
rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps the major version;
- otherwise any ``feat`` bumps the minor version;
- otherwise any ``fix`` or ``perf`` bumps the patch version;
- otherwise the base version is returned unchanged.

While the major version is ``0`` the public API is not considered stable, so
a breaking change bumps the minor version instead of releasing ``1.0.0``.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order).  Each commit appears in
exactly one group and entries are sorted by scope and subject, so the output
does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Iterable

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_PATCH_TYPES = frozenset({"fix", "perf"})
_GROUPS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_notes`` holds
    the descriptions of any ``BREAKING CHANGE`` footers, in message order.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


CommitLike = Commit | str


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    notes = _breaking_notes(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(body: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer values, joining continuation lines."""
    notes: list[list[str]] = []
    current: list[str] | None = None
    for line in body:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            if footer.group("token") in _BREAKING_TOKENS:
                current = [footer.group("value")]
                notes.append(current)
            else:
                current = None
        elif current is not None:
            current.append(line)
    joined = (" ".join(part.strip() for part in note if part.strip()) for note in notes)
    return tuple(note for note in joined if note)


def _as_commits(commits: Iterable[CommitLike]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[CommitLike]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*."""
    parsed = _as_commits(commits)
    if any(c.breaking for c in parsed):
        return "major"
    if any(c.type == "feat" for c in parsed):
        return "minor"
    if any(c.type in _PATCH_TYPES for c in parsed):
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after *base_version*.

    A leading ``v`` on *base_version* is accepted and dropped from the result.
    Raises :class:`ValueError` if *base_version* is not ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _group_of(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry_lines(commit: Commit) -> list[str]:
    scope = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {scope}{commit.subject}"]
    lines.extend(f"  - {note}" for note in commit.breaking_notes)
    return lines


def _sort_key(commit: Commit) -> tuple[str, str, str, tuple[str, ...]]:
    return (commit.scope or "", commit.subject, commit.type or "", commit.breaking_notes)


def render_release_notes(
    version: str, commits: Iterable[CommitLike], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for *version*."""
    grouped: dict[str, list[Commit]] = {key: [] for key, _ in _GROUPS}
    for commit in _as_commits(commits):
        if commit.subject:
            grouped[_group_of(commit)].append(commit)

    heading = f"## {version}" + (f" ({date})" if date else "")
    lines = [heading]
    for key, title in _GROUPS:
        if not grouped[key]:
            continue
        lines.extend(["", f"### {title}", ""])
        for commit in sorted(grouped[key], key=_sort_key):
            lines.extend(_entry_lines(commit))
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
