"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope, the
``!`` breaking marker, subject and a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages whose header does not follow the
convention are still returned, flagged with ``conventional=False``.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR, ``feat`` bumps MINOR, ``fix``/``perf``
  bump PATCH; other types and non-conventional commits do not bump;
- before 1.0.0 the public API is not stable, so every level shifts down by
  one: a breaking change bumps MINOR and ``feat`` bumps PATCH.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Entries are sorted by type, scope and subject, so the output does not depend on
the order in which commits are supplied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "ConventionalCommit",
    "bump_level",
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
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_LEVELS = ("patch", "minor", "major")
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


CommitLike = Union[str, ConventionalCommit]


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message`` into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, conventional=False)

    note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the text of a BREAKING CHANGE footer, including continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            stripped = continuation.strip()
            if not stripped or _FOOTER_TOKEN_RE.match(stripped):
                break
            parts.append(stripped)
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[CommitLike]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[CommitLike]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``."""
    level = -1
    for commit in _as_commits(commits):
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = max(level, _LEVELS.index("minor"))
        elif commit.type in _PATCH_TYPES:
            level = max(level, _LEVELS.index("patch"))
    return _LEVELS[level] if level >= 0 else None


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the version following ``base_version`` given ``commits``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix;
    the result never carries the prefix.  If no commit warrants a release the
    base version is returned unchanged.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = bump_level(commits)
    if major == 0 and level is not None:
        level = {"major": "minor", "minor": "patch", "patch": "patch"}[level]

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str, show_type: bool = False) -> str:
    if show_type and commit.type is not None:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
        return f"- **{label}:** {text}"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject.lower(), commit.subject)


def render_release_notes(
    version: str, commits: Iterable[CommitLike], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, using the footer
    text when present and the subject otherwise.
    """
    parsed = sorted(_as_commits(commits), key=_sort_key)
    breaking = [c for c in parsed if c.breaking]
    features = [c for c in parsed if not c.breaking and c.type == "feat"]
    fixes = [c for c in parsed if not c.breaking and c.type == "fix"]
    others = [c for c in parsed if not c.breaking and c.type not in ("feat", "fix")]

    sections = [
        ("Breaking Changes", [_entry(c, c.breaking_note or c.subject, True) for c in breaking]),
        ("Features", [_entry(c, c.subject) for c in features]),
        ("Bug Fixes", [_entry(c, c.subject) for c in fixes]),
        ("Other Changes", [_entry(c, c.subject, True) for c in others]),
    ]

    title = f"## {version} ({date})" if date else f"## {version}"
    lines = [title]
    for heading, entries in sections:
        if entries:
            lines += ["", f"### {heading}", "", *entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
