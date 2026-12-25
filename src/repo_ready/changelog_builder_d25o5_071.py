"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope, the
``!`` breaking marker, a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer and the subject.  Messages whose header does not follow the
``type(scope)!: subject`` shape are kept as non-conventional commits so they
can still be listed under "Other Changes".

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps the major version;
- a ``feat`` bumps the minor version;
- a ``fix`` or ``perf`` bumps the patch version;
- anything else (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release, so the base version is returned unchanged.

While the major version is ``0`` the public API is not considered stable, so
a breaking change bumps the minor version instead of releasing ``1.0.0``.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Entries within a group are sorted by scope and subject so the output does not
depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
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
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``conventional`` is ``False``) when the header
    does not follow the Conventional Commits format; ``subject`` then holds
    the whole first line.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a full commit message (header, optional body and footers)."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    body = "\n".join(lines[1:]).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, body=body)

    scope = (match.group("scope") or "").strip() or None
    breaking_description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for follow in lines[index + 1 :]:
            if not follow.strip() or _FOOTER_TOKEN_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*."""
    level = None
    for commit in _as_commits(commits):
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = "major"
        elif commit.type in _MINOR_TYPES:
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            candidate = None
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after *base_version*.

    *base_version* may carry a leading ``v``; the result never does.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str, show_type: bool = False) -> str:
    prefix = f"{commit.type}: " if show_type and commit.conventional else ""
    scope = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{scope}{text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "")


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for *version*."""
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in sorted(_as_commits(commits), key=_sort_key):
        if commit.breaking:
            breaking.append(_entry(commit, commit.breaking_description or commit.subject))
        elif commit.type == "feat":
            features.append(_entry(commit, commit.subject))
        elif commit.type == "fix":
            fixes.append(_entry(commit, commit.subject))
        else:
            other.append(_entry(commit, commit.subject, show_type=True))

    sections = [
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ]
    out = [f"## {version}"]
    for title, entries in sections:
        if entries:
            out.extend(["", f"### {title}", "", *entries])
    if len(out) == 1:
        out.extend(["", "No notable changes."])
    return "\n".join(out) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Parse *messages* and return the next version with its release notes."""
    commits = _as_commits(messages)
    version = next_version(base_version, commits)
    return Release(version=version, notes=render_release_notes(version, commits))
