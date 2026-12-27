"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking marker (``!`` after the type/scope or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer) and subject.  Messages
whose header does not match the specification are still returned, flagged
as non-conventional, so they can be listed under "Other Changes".

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR, a ``fix`` bumps
  PATCH, and any other commit leaves the version unchanged;
- while MAJOR is ``0`` the public API is not considered stable, so a
  breaking change bumps MINOR instead of MAJOR (``0.3.1`` -> ``0.4.0``)
  and never promotes the project to ``1.0.0``.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries inside each
section are sorted, so the output depends only on the set of commits and
not on their order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ConventionalCommit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z][A-Za-z0-9-]*(?:: | #)|BREAKING[ -]CHANGE: )"
)
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = "major", "minor", "patch"
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and is ``None`` for non-conventional messages,
    whose first line is kept as ``subject``.  ``breaking_note`` holds the
    text of a ``BREAKING CHANGE`` footer when one is present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    A footer value continues over following lines until a blank line or the
    next footer token.  An empty footer value yields ``""``.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    This is the SemVer level the commits call for, before 0.x adjustment.
    """
    level = None
    for commit in _coerce(commits):
        if commit.breaking:
            return _MAJOR
        if commit.type == "feat":
            level = _MINOR
        elif commit.type == "fix" and level is None:
            level = _PATCH
    return level


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following *base_version* for *commits*.

    *base_version* must be ``MAJOR.MINOR.PATCH`` with an optional ``v``
    prefix; the result never carries the prefix.  Raises :class:`ValueError`
    for any other version string.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if level == _MAJOR and major == 0:
        level = _MINOR

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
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
    if section == "Other Changes" and commit.conventional:
        label = commit.type + (f"({commit.scope})" if commit.scope else "")
    else:
        label = commit.scope
    entry = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    if commit.breaking_note:
        entry += f"\n  - {commit.breaking_note}"
    return entry


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for *version*.

    Breaking commits are listed only under Breaking Changes.  Empty sections
    are omitted; a release without commits says so explicitly.
    """
    grouped: dict[str, list[str]] = {name: [] for name in _SECTIONS}
    for commit in _coerce(commits):
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    heading = f"## {version}" + (f" - {date}" if date else "")
    blocks = [heading]
    for name in _SECTIONS:
        if grouped[name]:
            blocks.append(f"### {name}")
            blocks.append("\n".join(sorted(grouped[name])))
    if len(blocks) == 1:
        blocks.append("No changes.")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str,
    messages: Iterable[str],
    date: str | None = None,
) -> dict[str, Any]:
    """Parse *messages* and return the next version and its release notes."""
    commits = _coerce(messages)
    version = next_version(base_version, commits)
    return {"version": version, "notes": render_release_notes(version, commits, date)}
