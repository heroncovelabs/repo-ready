"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`.  A header has the form ``type(scope)!: subject``
where the scope and ``!`` are optional; a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer in the body also marks the commit as breaking.
Messages whose header does not match are kept as non-conventional commits so
they still appear under "Other Changes".

:func:`next_version` derives the next version from a base version and the
commits since it:

- ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch.
- ``0.y.z`` (pre-1.0): breaking -> minor, ``feat`` -> minor, ``fix`` -> patch,
  so a breaking change never jumps to ``1.0.0`` on its own.

Other commit types do not trigger a release; the base version is returned
unchanged.  :func:`render_release_notes` groups commits into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted) and
sorts each group by scope then subject, so identical commit sets always render
identically regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "SECTIONS",
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_LEVEL_RANK = {None: 0, PATCH: 1, MINOR: 2, MAJOR: 3}

#: Release note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit; ``type`` is ``None`` for non-conventional messages."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The computed next ``version`` and its Markdown ``notes``."""

    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit ``message`` into a :class:`ConventionalCommit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text (continuation lines joined)."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip():
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``) into integers."""
    match = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _commit_level(commit: ConventionalCommit) -> str | None:
    if commit.breaking:
        return MAJOR
    if commit.type == "feat":
        return MINOR
    if commit.type == "fix":
        return PATCH
    return None


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the strongest SemVer bump the commits require, or ``None``."""
    levels = (_commit_level(commit) for commit in _coerce(commits))
    return max(levels, key=_LEVEL_RANK.__getitem__, default=None)


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` given the ``commits`` since it."""
    major, minor, patch = parse_version(base)
    level = bump_level(commits)
    if level == MAJOR and major == 0:
        level = MINOR
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if section == "Other Changes" and commit.conventional:
        text = f"{commit.type}: {text}"
    if section == "Breaking Changes" and commit.breaking_note:
        text = f"{text} ({commit.breaking_note})"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[ConventionalCommit]] = {title: [] for title in SECTIONS}
    for commit in _coerce(commits):
        if commit.subject:
            grouped[_section(commit)].append(commit)

    lines = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(grouped[title], key=lambda c: (c.scope or "", c.subject, c.type or ""))
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [_entry(commit, title) for commit in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(base: str, commits: Iterable[str | ConventionalCommit]) -> Release:
    """Compute the next version from ``base`` and render its release notes."""
    parsed = _coerce(commits)
    version = next_version(base, parsed)
    return Release(version=version, notes=render_release_notes(version, parsed))
