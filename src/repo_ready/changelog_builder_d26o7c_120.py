"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
whose header does not follow the convention are kept as non-conventional
commits so they still appear in the release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits: breaking changes bump major, ``feat`` bumps
minor and ``fix`` bumps patch.  While the major version is ``0`` the public
API is not considered stable, so every bump is shifted down one level
(breaking -> minor, feat -> patch, fix -> patch).

``render_release_notes`` produces Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes.  Entries inside each group are sorted
by scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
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

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = "major", "minor", "patch"
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the whole first line of the message.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


@dataclass(frozen=True)
class Release:
    """The computed next version and its Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a single commit message.

    Raises :class:`ValueError` for a blank message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type="", scope=None, subject=header, conventional=False)

    description = _breaking_footer(lines[1:])
    scope = (match.group("scope") or "").strip() or None
    return Commit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until the next footer
    token or the end of the message.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("value").strip()]
        for continuation in body[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    level = None
    for commit in commits:
        if commit.breaking:
            return _MAJOR
        if commit.type == "feat":
            level = _MINOR
        elif commit.type == "fix" and level is None:
            level = _PATCH
    return level


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  When no
    commit warrants a release, the base version is returned unchanged.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = bump_level(commits)
    if major == 0 and level is not None:
        level = _MINOR if level == _MAJOR else _PATCH

    if level == _MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == _MINOR:
        minor, patch = minor + 1, 0
    elif level == _PATCH:
        patch += 1
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit, section: str) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    text = commit.subject
    if section == "breaking" and commit.breaking_description:
        text = f"{text} — {commit.breaking_description}"
    if section == "other":
        prefix = f"{commit.type}({commit.scope})" if commit.scope else commit.type
        return f"- {prefix}: {text}"
    return f"- **{commit.scope}:** {text}" if commit.scope else f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Empty sections are omitted; a release without commits says so.
    """
    grouped: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        grouped[_section(commit)].append(commit)

    lines = [f"## {version}", ""]
    for key, title in _SECTIONS:
        entries = sorted(grouped[key], key=lambda c: (c.scope or "", c.subject, c.type))
        if not entries:
            continue
        lines += [f"### {title}", ""]
        lines += [_entry(commit, key) for commit in entries]
        lines.append("")
    if len(lines) == 2:
        lines += ["_No notable changes._", ""]
    return "\n".join(lines)


def build_release(base: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base, commits)
    return Release(version=version, notes=render_release_notes(version, commits))
