"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the
colon and/or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
whose header does not match the specification are kept as non-conventional
commits rather than rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y`` (initial development): the minor component plays the role of
  major, so a breaking change bumps minor and ``feat``/``fix`` bump patch.

When no commit warrants a release the base version is returned unchanged.

``render_release_notes`` renders Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes.  Entries within a group are sorted by
scope and subject so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, whose
    ``subject`` is simply the first line of the message.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _breaking_notes(body_lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer texts, joining continuation lines."""
    notes: list[str] = []
    current: list[str] | None = None
    for line in body_lines:
        match = _BREAKING_FOOTER_RE.match(line)
        if match:
            if current is not None:
                notes.append(" ".join(current).strip())
            current = [match.group("note").strip()]
        elif current is not None and line.strip() and not _FOOTER_TOKEN_RE.match(line):
            current.append(line.strip())
        elif current is not None:
            notes.append(" ".join(current).strip())
            current = None
    if current is not None:
        notes.append(" ".join(current).strip())
    return tuple(note for note in notes if note)


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if not match:
        return ConventionalCommit(type=None, scope=None, subject=header)
    notes = _breaking_notes(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _as_commits(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _bump_level(commit: ConventionalCommit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` if ``base`` is not a plain semantic version.
    """
    match = _VERSION_RE.match(base.strip())
    if not match:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    level = max((_bump_level(c) for c in _as_commits(commits)), default=0)
    if major == 0 and level:
        # Pre-1.0: shift every bump down one component (breaking -> minor).
        level = max(level - 1, _PATCH)
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str, show_type: bool) -> str:
    label = commit.type if show_type and commit.type else ""
    if commit.scope:
        label = f"{label}({commit.scope})" if label else commit.scope
    return f"- **{label}:** {text}" if label else f"- {text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str, tuple[str, ...]]:
    return (commit.type or "", commit.scope or "", commit.subject, commit.breaking_notes)


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes (using their
    footer notes when present); remaining commits go to Features, Bug Fixes
    or Other Changes.  Empty groups are omitted.
    """
    parsed = sorted(_as_commits(commits), key=_sort_key)
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in parsed:
        if commit.breaking:
            for text in commit.breaking_notes or (commit.subject,):
                breaking.append(_entry(commit, text, show_type=False))
        elif commit.type == "feat":
            features.append(_entry(commit, commit.subject, show_type=False))
        elif commit.type == "fix":
            fixes.append(_entry(commit, commit.subject, show_type=False))
        else:
            other.append(_entry(commit, commit.subject, show_type=True))

    sections = [f"## {version}"]
    for title, entries in (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ):
        if entries:
            sections.append(f"### {title}\n\n" + "\n".join(entries))
    return "\n\n".join(sections) + "\n"
