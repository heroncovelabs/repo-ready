"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
following the `Conventional Commits 1.0.0
<https://www.conventionalcommits.org/en/v1.0.0/>`_ header grammar
``type(scope)!: subject`` plus the ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages whose header does not match are kept
as non-conventional commits so nothing is silently dropped.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- breaking change -> major bump (minor bump while the major version is ``0``);
- ``feat`` -> minor bump;
- ``fix`` or ``perf`` -> patch bump;
- anything else (including non-conventional commits) -> no release, the base
  version is returned unchanged.

``render_release_notes`` renders grouped Markdown with sections in the fixed
order Breaking Changes, Features, Bug Fixes, Other Changes.  Entries within a
section are sorted by scope and subject so the output does not depend on the
order commits were supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional messages, whose ``subject`` is
    then the first line of the message.  ``breaking_description`` holds the
    ``BREAKING CHANGE`` footer text when one is present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message.

    Raises :class:`ValueError` for an empty or whitespace-only message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    breaking_description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(group) for group in match.groups())
    return major, minor, patch


def _as_commits(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def next_version(
    base_version: str,
    commits: Iterable[str | ConventionalCommit],
) -> str:
    """Return the next version after ``base_version`` for ``commits``.

    ``base_version`` may carry a leading ``v``; the result never does.
    """
    major, minor, patch = _parse_version(base_version)
    parsed = _as_commits(commits)
    if any(commit.breaking for commit in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in parsed):
        return f"{major}.{minor + 1}.0"
    if any(commit.type in _PATCH_TYPES for commit in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type in _PATCH_TYPES:
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.breaking and commit.breaking_description:
        text = f"{commit.subject} ({commit.breaking_description})"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one section; empty sections are omitted.
    """
    grouped: dict[str, list[ConventionalCommit]] = {name: [] for name in _SECTIONS}
    for commit in _as_commits(commits):
        grouped[_section(commit)].append(commit)

    heading = f"## {version}" + (f" - {date}" if date else "")
    out = [heading]
    for name in _SECTIONS:
        entries = sorted(
            grouped[name], key=lambda c: (c.scope or "", c.subject, c.type or "")
        )
        if not entries:
            continue
        out.extend(["", f"### {name}", ""])
        out.extend(_entry(commit) for commit in entries)
    return "\n".join(out) + "\n"


def build_release(
    base_version: str,
    messages: Iterable[str],
    date: str | None = None,
) -> tuple[str, str]:
    """Return ``(next_version, release_notes_markdown)`` for commit messages."""
    commits = _as_commits(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits, date)
