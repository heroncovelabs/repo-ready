"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information (a ``!`` after the
type/scope or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
whose header does not match the convention are kept as non-conventional
commits instead of being rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR, a ``fix`` bumps PATCH;
- before 1.0.0 (``0.y.z``) the public API is not considered stable, so a
  breaking change bumps MINOR instead of MAJOR;
- when no commit warrants a release the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Entries within a group are sorted, so the output depends only on the set of
commits and not on their order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: \s*(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_BUMP_ORDER = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the text of a ``BREAKING CHANGE`` footer, if any.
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
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a commit ``message`` into a :class:`Commit`.

    Raises :class:`ValueError` if the message is empty.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_footer(lines[1:])
    return Commit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope,
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer in ``body``.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return "\n".join(part for part in parts if part) or None
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the SemVer bump (``"major"``, ``"minor"``, ``"patch"``) or ``None``.

    The level ignores the 0.x rule; :func:`next_version` applies it.
    """
    level = -1
    for commit in commits:
        if commit.breaking:
            level = max(level, 2)
        elif commit.type == "feat":
            level = max(level, 1)
        elif commit.type == "fix":
            level = max(level, 0)
    return _BUMP_ORDER[level] if level >= 0 else None


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base_version`` given ``commits``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v``
    prefix; the result never carries the prefix.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    bump = bump_level(commits)
    if bump == "major" and major == 0:
        bump = "minor"

    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    groups: dict[str, list[tuple[str, str, str]]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in commits:
        if commit.breaking:
            section, label = "Breaking Changes", commit.scope
        elif commit.type == "feat":
            section, label = "Features", commit.scope
        elif commit.type == "fix":
            section, label = "Bug Fixes", commit.scope
        else:
            section, label = "Other Changes", _type_label(commit)
        groups[section].append((label or "", commit.subject, _entry(label, commit)))

    lines = [f"## {version}"]
    for title, entries in groups.items():
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [entry for _, _, entry in sorted(entries)]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"


def _type_label(commit: Commit) -> str | None:
    if commit.type is None:
        return None
    if commit.scope is None:
        return commit.type
    return f"{commit.type}({commit.scope})"


def _entry(label: str | None, commit: Commit) -> str:
    entry = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    if commit.breaking_note:
        entry += "".join(f"\n  {line}" for line in commit.breaking_note.splitlines())
    return entry


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return Release(version=version, notes=render_release_notes(version, commits))
