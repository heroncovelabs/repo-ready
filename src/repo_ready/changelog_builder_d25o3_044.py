"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information (a ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
that do not follow the convention are kept as non-conventional commits so
they still appear in the release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version, a ``feat`` the minor version
  and a ``fix`` the patch version; the highest level wins;
- before 1.0.0 every level shifts down by one: a breaking change bumps the
  minor version and a ``feat`` or ``fix`` bumps the patch version;
- when no commit warrants a release the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into *Breaking Changes*,
*Features*, *Fixes* and *Other Changes* (in that order, empty groups
omitted).  Entries inside a group are sorted by scope and subject, so the
output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][\w-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
_SECTIONS = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = (match.group("scope") or "").strip() or None
    breaking_note = _breaking_footer(lines[1:])
    return Commit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope,
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuations."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the SemVer level the commits call for, ignoring 0.x rules."""
    level = None
    for commit in commits:
        if commit.breaking:
            return MAJOR
        if commit.type == "feat":
            level = MINOR
        elif commit.type == "fix" and level is None:
            level = PATCH
    return level


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def _effective_bump(major: int, level: str | None) -> str | None:
    if major == 0 and level is not None:
        return MINOR if level == MAJOR else PATCH
    return level


def _apply_bump(base: tuple[int, int, int], bump: str | None) -> str:
    major, minor, patch = base
    if bump == MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif bump == MINOR:
        minor, patch = minor + 1, 0
    elif bump == PATCH:
        patch += 1
    return f"{major}.{minor}.{patch}"


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base_version`` for ``commits``."""
    base = _parse_version(base_version)
    return _apply_bump(base, _effective_bump(base[0], bump_level(commits)))


def _entry(commit: Commit, text: str) -> str:
    return f"**{commit.scope}:** {text}" if commit.scope else text


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "")


def render_release_notes(
    version: str, commits: Iterable[Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    groups: dict[str, list[str]] = {section: [] for section in _SECTIONS}
    for commit in sorted(commits, key=_sort_key):
        if commit.breaking:
            text = commit.breaking_note or commit.subject
            groups["Breaking Changes"].append(_entry(commit, text))
        elif commit.type == "feat":
            groups["Features"].append(_entry(commit, commit.subject))
        elif commit.type == "fix":
            groups["Fixes"].append(_entry(commit, commit.subject))
        else:
            text = commit.subject
            if commit.type is not None:
                text = f"{text} ({commit.type})"
            groups["Other Changes"].append(_entry(commit, text))

    heading = f"## {version}" + (f" - {date}" if date else "")
    out = [heading]
    for section in _SECTIONS:
        if groups[section]:
            out += ["", f"### {section}", ""]
            out += [f"- {item}" for item in groups[section]]
    return "\n".join(out) + "\n"


def build_release(
    base_version: str, messages: Sequence[str], date: str | None = None
) -> Release:
    """Parse ``messages`` and compute the next version and its notes."""
    commits = [parse_commit(message) for message in messages]
    base = _parse_version(base_version)
    bump = _effective_bump(base[0], bump_level(commits))
    version = _apply_bump(base, bump)
    return Release(version, bump, render_release_notes(version, commits, date))
