"""Conventional Commits parser and deterministic changelog/next-version builder.

``parse_commit`` turns a full commit message into a :class:`ConventionalCommit`,
``compute_next_version`` derives the next semantic version from a base version
and a commit list, ``render_release_notes`` renders grouped Markdown notes, and
``build_release`` does both at once.

Version rules:

====================  ==========  =========
Highest change        ``>=1.0.0`` ``0.y.z``
====================  ==========  =========
breaking              major       minor
``feat``              minor       minor
any other commit      patch       patch
no commits            unchanged   unchanged
====================  ==========  =========

A ``0.y.z`` version is never promoted to ``1.0.0`` automatically.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "Release",
    "build_release",
    "compute_next_version",
    "parse_commit",
    "render_release_notes",
]

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# A git-trailer style footer: ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]+|$)| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
# Display order of the release note groups.
_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    For a non-conventional commit ``type`` is ``None`` and ``subject`` is the
    whole first line.  ``type`` is otherwise lower-cased, ``scope`` is ``None``
    when absent or blank, and ``breaking_description`` holds the text of any
    ``BREAKING CHANGE`` footers, collapsed to one line.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def group(self) -> str:
        """Return the release note group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type == "fix":
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Release:
    """The next version together with its rendered release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one full commit ``message`` (header, body and footers).

    A ``!`` in the header or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
    footer marks the commit as breaking.  Footers must be separated from the
    header or body by a blank line.  A non-conventional header is not an error,
    and a breaking footer below it is still honoured.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if it
    is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    if not message.strip():
        raise ValueError("commit message must not be blank")

    lines = message.strip().splitlines()
    header = lines[0].strip()
    footer_breaking, description = _breaking_footer(lines[1:])
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            subject=header,
            breaking=footer_breaking,
            breaking_description=description,
        )
    return ConventionalCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=footer_breaking or match.group("bang") is not None,
        breaking_description=description,
    )


def compute_next_version(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``commits`` may hold raw messages or parsed commits; see the module
    docstring for the bump rules.  A leading ``v`` and any pre-release or build
    metadata on ``base_version`` are accepted but dropped from the result.

    Raises ``ValueError`` if ``base_version`` is not a semantic version or a
    message is blank, and ``TypeError`` for a commit list or item of the wrong
    type.
    """
    match = _SEMVER_RE.match(base_version.strip()) if isinstance(base_version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {commit.group for commit in _parsed(commits)}
    if "Breaking Changes" in groups and major > 0:
        return f"{major + 1}.0.0"
    if "Breaking Changes" in groups or "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Render Markdown release notes for ``version``.

    Commits are grouped under Breaking Changes, Features, Fixes and Other
    Changes (in that order, empty groups omitted), appear exactly once and keep
    their input order within a group.

    Raises ``ValueError`` for a blank version or message, and ``TypeError`` for
    a commit list or item of the wrong type.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    grouped: dict[str, list[ConventionalCommit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _parsed(commits):
        grouped[commit.group].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: Iterable[str | ConventionalCommit]) -> Release:
    """Compute the next version and render its release notes.

    Raises the same errors as :func:`compute_next_version`.
    """
    parsed = _parsed(commits)
    version = compute_next_version(base_version, parsed)
    return Release(version=version, notes=render_release_notes(version, parsed))


def _breaking_footer(lines: list[str]) -> tuple[bool, str | None]:
    """Return whether ``lines`` hold a breaking footer, and its description."""
    breaking = False
    in_footers = False
    collecting = False
    after_blank = False
    parts: list[str] = []
    for line in lines:
        match = _FOOTER_RE.match(line.rstrip())
        if match is not None and (in_footers or after_blank):
            in_footers = True
            collecting = match.group("token") in _BREAKING_TOKENS
            if collecting:
                breaking = True
                parts.append(match.group("value"))
        elif collecting:
            parts.append(line)
        after_blank = not line.strip()
    return breaking, _one_line(" ".join(parts)) or None


def _parsed(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a single string")
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def _render_commit(commit: ConventionalCommit) -> list[str]:
    subject = _one_line(commit.subject)
    if commit.scope:
        subject = f"**{_one_line(commit.scope)}:** {subject}"
    lines = [f"- {subject}"]
    if commit.breaking_description:
        lines.append(f"  - {_one_line(commit.breaking_description)}")
    return lines


def _one_line(text: str) -> str:
    return " ".join(text.split())
