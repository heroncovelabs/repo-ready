"""Conventional Commits parsing, SemVer bumping and release-note rendering.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information (``!`` after the
type/scope, or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).
Messages whose header does not follow the convention are still returned, as
non-conventional commits with ``type`` set to ``None``.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version, or the minor version while the
  base is ``0.x`` (pre-1.0 APIs are considered unstable);
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- any other commit leaves the version unchanged.

``render_release_notes`` renders Markdown release notes grouped into
breaking changes, features, bug fixes and other changes, in that order.
Entries within a group are sorted by scope and subject, so the output does
not depend on the order in which commits are supplied.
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
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR, _MINOR, _PATCH = 3, 2, 1
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``scope`` is ``None``, ``breaking`` is
    ``False``) when the header does not follow Conventional Commits; the
    ``subject`` is then the first line of the message.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    footers = _breaking_footers(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(footers),
        breaking_notes=tuple(note for note in footers if note),
    )


def _breaking_footers(body_lines: list[str]) -> list[str]:
    """Return ``BREAKING CHANGE`` footer texts, joining continuation lines."""
    notes: list[list[str]] = []
    in_note = False
    for line in body_lines:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            notes.append([footer.group("note").strip()])
            in_note = True
        elif _FOOTER_RE.match(line) or not line.strip():
            in_note = False
        elif in_note:
            notes[-1].append(line.strip())
    return [" ".join(part for part in note if part) for note in notes]


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def _bump_level(commit: ConventionalCommit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return 0


def next_version(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.  The
    base version is returned unchanged when no commit warrants a release.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(commit) for commit in _coerce(commits)), default=0)
    if level == _MAJOR and major == 0:
        level = _MINOR

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    scope = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {scope}{commit.subject}"


def _other_entry(commit: ConventionalCommit) -> str:
    """Render a commit that has no dedicated section, keeping its type."""
    if not commit.is_conventional:
        return f"- {commit.subject}"
    scope = f"({commit.scope})" if commit.scope else ""
    return f"- {commit.type}{scope}: {commit.subject}"


def _breaking_entry(commit: ConventionalCommit) -> str:
    lines = [_entry(commit)]
    lines.extend(f"  - {note}" for note in commit.breaking_notes)
    return "\n".join(lines)


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "")


def render_release_notes(
    version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections appear in the order Breaking Changes, Features, Bug Fixes and
    Other Changes; empty sections are omitted.  A breaking commit is listed
    only under Breaking Changes, followed by its footer notes.
    """
    breaking: list[ConventionalCommit] = []
    features: list[ConventionalCommit] = []
    fixes: list[ConventionalCommit] = []
    other: list[ConventionalCommit] = []
    for commit in _coerce(commits):
        if commit.breaking:
            breaking.append(commit)
        elif commit.type == "feat":
            features.append(commit)
        elif commit.type == "fix":
            fixes.append(commit)
        else:
            other.append(commit)

    sections = [
        ("Breaking Changes", breaking, _breaking_entry),
        ("Features", features, _entry),
        ("Bug Fixes", fixes, _entry),
        ("Other Changes", other, _other_entry),
    ]

    parts = [f"## {version}"]
    for title, group, render in sections:
        if group:
            entries = [render(commit) for commit in sorted(group, key=_sort_key)]
            parts.append(f"### {title}\n\n" + "\n".join(entries))
    if len(parts) == 1:
        parts.append("No notable changes.")
    return "\n\n".join(parts) + "\n"
