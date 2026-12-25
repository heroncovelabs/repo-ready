"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`Commit` following the
`Conventional Commits 1.0.0 <https://www.conventionalcommits.org/>`_ header
grammar ``type(scope)!: subject``.  A change is breaking when the header
carries ``!`` or the message has a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages that do not match the grammar are kept
as non-conventional commits so they still show up in the release notes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base version:

- from ``1.0.0`` on, a breaking change bumps major, ``feat`` bumps minor and
  ``fix`` bumps patch;
- before ``1.0.0`` (``0.y.z``) the public API is not stable, so a breaking
  change bumps minor and ``feat``/``fix`` bump patch;
- commits of any other type (or non-conventional ones) do not trigger a
  release, so the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Entries within a group are sorted, so the output does not depend on the order
of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z-]+|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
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


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the next SemVer version after ``base`` for ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``;
    the result never carries the prefix.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    commits = list(commits)
    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type == "feat" for commit in commits)
    fix = any(commit.type == "fix" for commit in commits)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
    else:
        if breaking:
            return f"{major + 1}.0.0"
        if feature:
            return f"{major}.{minor + 1}.0"
        if fix:
            return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: Commit, section: str) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if section in ("Features", "Bug Fixes"):
        label = commit.scope
    else:
        label = commit.type + (f"({commit.scope})" if commit.scope else "")
    text = f"**{label}:** {commit.subject}" if label else commit.subject
    if commit.breaking_description:
        text += f" — {commit.breaking_description}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[Commit]] = {name: [] for name in _SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(commit)

    heading = f"## {version}" + (f" - {date}" if date else "")
    lines = [heading]
    for name in _SECTIONS:
        entries = sorted(_entry(commit, name) for commit in grouped[name])
        if entries:
            lines += ["", f"### {name}", "", *entries]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"


def build_release(
    base: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base, commits)
    return version, render_release_notes(version, commits, date)
