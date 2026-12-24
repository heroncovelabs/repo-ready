"""Conventional Commits parser with SemVer bumping and release notes.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version,
``render_release_notes`` renders grouped Markdown and ``build_release`` does
both from one commit list.

Version rules:

- From ``1.0.0`` on, a breaking change bumps major, otherwise ``feat`` bumps
  minor, otherwise any commit bumps patch.
- Before ``1.0.0`` (``0.x``), a breaking change or ``feat`` bumps minor and any
  other commit bumps patch.  ``1.0.0`` is never reached automatically.
- With no commits the version is unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE(?::(?:[ \t]+|$)| #)(?P<text>.*)$")
# Any footer token; marks where a preceding breaking-change value ends.
_FOOTER_RE = re.compile(r"^(?:BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]|$)| #)")
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)

_BREAKING = "Breaking Changes"
_FEATURES = "Features"
_FIXES = "Fixes"
_OTHER = "Other Changes"
_GROUP_TITLES = (_BREAKING, _FEATURES, _FIXES, _OTHER)


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``breaking_changes`` holds
    the text of each ``BREAKING CHANGE`` footer on a single line.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_changes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        """Return whether the header followed Conventional Commits."""
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The next version together with its Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a full commit ``message``.

    A header of the form ``type(scope)!: subject`` is conventional; any other
    header is kept as a non-conventional commit.  A commit is breaking if the
    header has ``!`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer
    follows a blank line.  Footers are honoured on non-conventional commits
    too, so a declared break is never lost.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    if not message.strip():
        raise ValueError("commit message must not be blank")

    lines = message.strip().splitlines()
    header = lines[0].strip()
    footers = _breaking_footers(lines[1:])
    texts = tuple(text for text in footers if text)

    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(None, header, breaking=bool(footers), breaking_changes=texts)
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or bool(footers),
        breaking_changes=texts,
    )


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version that follows ``base``.

    ``commits`` holds raw messages or :class:`Commit` values.  A leading ``v``
    and pre-release or build metadata on ``base`` are accepted but dropped.
    See the module docstring for the bump rules.

    Raises ``ValueError`` if ``base`` is not a semantic version or a message is
    blank, and ``TypeError`` for a commit of the wrong type.
    """
    match = _SEMVER_RE.fullmatch(base.strip()) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {_group(commit) for commit in _parsed(commits)}
    if _BREAKING in groups and major > 0:
        return f"{major + 1}.0.0"
    if _BREAKING in groups or _FEATURES in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes,
    with empty groups omitted.  Each commit is listed once, in input order
    within its group.  Breaking-change footer text is nested under its commit.

    Raises ``ValueError`` for a blank version or message, and ``TypeError`` for
    a commit of the wrong type.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    grouped: dict[str, list[Commit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _parsed(commits):
        grouped[_group(commit)].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            scope = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
            lines.append(f"- {scope}{_one_line(commit.subject)}")
            lines += [f"  - {_one_line(text)}" for text in commit.breaking_changes]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base: str, commits: Iterable[str | Commit]) -> Release:
    """Return the next version after ``base`` and its release notes.

    Raises the same errors as :func:`next_version`.
    """
    parsed = _parsed(commits)
    version = next_version(base, parsed)
    return Release(version, render_release_notes(version, parsed))


def _breaking_footers(lines: list[str]) -> list[str]:
    """Return the value of each breaking footer found after the first blank line."""
    footers: list[list[str]] = []
    seen_blank = False
    collecting = False
    for line in lines:
        if not line.strip():
            seen_blank = True
            continue
        match = _BREAKING_RE.match(line.rstrip()) if seen_blank else None
        if match is not None:
            footers.append([match.group("text")])
            collecting = True
        elif _FOOTER_RE.match(line):
            collecting = False
        elif collecting:
            footers[-1].append(line)
    return [_one_line(" ".join(parts)) for parts in footers]


def _parsed(commits: Iterable[str | Commit]) -> list[Commit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a single string")
    return [item if isinstance(item, Commit) else parse_commit(item) for item in commits]


def _group(commit: Commit) -> str:
    if commit.breaking:
        return _BREAKING
    if commit.type == "feat":
        return _FEATURES
    if commit.type == "fix":
        return _FIXES
    return _OTHER


def _one_line(text: str) -> str:
    return " ".join(text.split())
