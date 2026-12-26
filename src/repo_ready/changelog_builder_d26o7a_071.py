"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope, the
``!`` breaking marker, the subject and any ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages whose header does not follow the
convention are still returned, flagged with ``conventional=False``.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps MAJOR;
- otherwise any ``feat`` bumps MINOR;
- otherwise any ``fix`` bumps PATCH;
- otherwise the version is unchanged.

While the base version is ``0.y.z`` the public API is not considered stable,
so a breaking change bumps MINOR instead of MAJOR (``0.3.1`` -> ``0.4.0``).

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order).  Entries keep the
order of the input commits, so the same input always yields the same output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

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
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]|[ \t]#)"
)
_VERSION_RE = re.compile(r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")

_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message."""

    header: str
    type: Optional[str] = None
    scope: Optional[str] = None
    subject: str = ""
    breaking: bool = False
    breaking_description: Optional[str] = None
    conventional: bool = False


CommitLike = Union[str, ConventionalCommit]


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message`` into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(header=header, subject=header)

    scope = (match.group("scope") or "").strip() or None
    footer_description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        header=header,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or footer_description is not None,
        breaking_description=footer_description or None,
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> Optional[str]:
    """Return the text of the first breaking-change footer, or ``None``.

    The footer value continues over following lines until the next footer
    token or the end of the message.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[CommitLike]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[CommitLike]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``."""
    level: Optional[str] = None
    for commit in _as_commits(commits):
        if commit.breaking:
            candidate: Optional[str] = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            candidate = None
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the next SemVer version after ``base_version`` for ``commits``.

    A leading ``v`` on ``base_version`` is accepted and preserved.  Raises
    :class:`ValueError` if ``base_version`` is not ``MAJOR.MINOR.PATCH``.
    """
    base = base_version.strip()
    match = _VERSION_RE.match(base)
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    prefix = "v" if base.startswith("v") else ""
    major, minor, patch = (int(match.group(g)) for g in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{prefix}{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[CommitLike], date: Optional[str] = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, described by
    their footer text when present and by their subject otherwise.  Commits
    that are neither ``feat`` nor ``fix`` (including non-conventional ones)
    go under Other Changes with their full header.
    """
    sections: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in _as_commits(commits):
        if not commit.header:
            continue
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            sections["Breaking Changes"].append(_entry(commit, text))
        elif commit.type == "feat":
            sections["Features"].append(_entry(commit, commit.subject))
        elif commit.type == "fix":
            sections["Bug Fixes"].append(_entry(commit, commit.subject))
        else:
            sections["Other Changes"].append(f"- {commit.header}")

    title = f"## {version}" + (f" ({date})" if date else "")
    out = [title]
    for name, entries in sections.items():
        if entries:
            out.extend(["", f"### {name}", "", *entries])
    if len(out) == 1:
        out.extend(["", "No notable changes."])
    return "\n".join(out) + "\n"


def build_release(
    base_version: str, commits: Iterable[CommitLike], date: Optional[str] = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes_markdown)`` for ``commits``."""
    parsed = _as_commits(commits)
    version = next_version(base_version, parsed)
    return version, render_release_notes(version, parsed, date)
