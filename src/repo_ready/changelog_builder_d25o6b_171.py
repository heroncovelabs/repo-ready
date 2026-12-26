"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
following the `Conventional Commits 1.0.0
<https://www.conventionalcommits.org/en/v1.0.0/>`_ header grammar
``type(scope)!: subject``.  A commit is breaking when its header carries
``!`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer is present.
Messages that do not match the grammar are still returned, flagged with
``conventional=False``, so callers never lose commits.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version:

- breaking change: major bump (minor bump while the base is ``0.x``);
- ``feat``: minor bump (patch bump while the base is ``0.x``);
- ``fix`` / ``perf``: patch bump;
- anything else: no release, the base version is returned unchanged.

The ``0.x`` rules follow the SemVer convention that the minor component of a
pre-1.0 version is the compatibility boundary.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Entries within a group are sorted by scope and subject, so the output depends
only on the set of commits, not on their order.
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
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first message line.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    conventional: bool = False


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    rest = lines[1:]
    match = _HEADER_RE.match(header)
    scope = match.group("scope") if match else None
    if match is None or (scope is not None and not scope.strip()):
        return ConventionalCommit(subject=header, body="\n".join(rest).strip())

    breaking_description = _breaking_footer(rest)
    return ConventionalCommit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body="\n".join(rest).strip(),
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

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


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"expected a MAJOR.MINOR.PATCH version, got {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def next_version(base_version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the version that follows ``base_version`` given ``commits``.

    Raises :class:`ValueError` if ``base_version`` is not ``MAJOR.MINOR.PATCH``.
    """
    major, minor, patch = _parse_version(base_version)
    commits = list(commits)
    if any(commit.breaking for commit in commits):
        level = "major"
    elif any(commit.type == "feat" for commit in commits):
        level = "minor"
    elif any(commit.type in _PATCH_TYPES for commit in commits):
        level = "patch"
    else:
        return f"{major}.{minor}.{patch}"

    if major == 0:
        # Pre-1.0: every level shifts down one component.
        level = {"major": "minor", "minor": "patch", "patch": "patch"}[level]

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ConventionalCommit, text: str) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str, str]:
    return (
        commit.scope or "",
        commit.subject,
        commit.type or "",
        commit.breaking_description or "",
    )


def render_release_notes(version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    ordered = sorted(commits, key=_sort_key)
    groups = [
        (
            "Breaking Changes",
            [
                _entry(c, c.breaking_description or c.subject)
                for c in ordered
                if c.breaking
            ],
        ),
        ("Features", [_entry(c, c.subject) for c in ordered if c.type == "feat"]),
        ("Bug Fixes", [_entry(c, c.subject) for c in ordered if c.type == "fix"]),
        (
            "Other Changes",
            [_entry(c, c.subject) for c in ordered if c.type not in {"feat", "fix"}],
        ),
    ]

    out = [f"## {version}"]
    for title, entries in groups:
        if entries:
            out.extend(["", f"### {title}", "", *entries])
    if len(out) == 1:
        out.extend(["", "_No changes._"])
    return "\n".join(out) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)
