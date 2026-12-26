"""Conventional Commits parsing and deterministic release note building."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z0-9][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?:\s*(?P<subject>.+?)\s*$"
)
_VERSION_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)

@dataclass(frozen=True)
class Commit:
    """A parsed commit message."""

    type: str
    scope: str | None
    breaking: bool
    subject: str
    message: str = ""

    @property
    def is_breaking(self) -> bool:
        return self.breaking

def parse_commit(message: str) -> Commit | None:
    """Parse a Conventional Commit message, returning None for other messages."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")

    lines = message.strip().splitlines()
    if not lines:
        return None

    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None

    body = "\n".join(lines[1:])
    breaking_footer = any(
        re.match(r"^\s*BREAKING[ -]CHANGE:\s*\S", line, re.IGNORECASE)
        for line in lines[1:]
    )

    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope and scope.strip() else None,
        breaking=bool(match.group("breaking")) or breaking_footer,
        subject=match.group("subject").strip(),
        message=body,
    )

def parse_commits(messages: Iterable[str]) -> list[Commit]:
    """Parse messages and retain only valid Conventional Commits."""
    parsed: list[Commit] = []
    for message in messages:
        commit = parse_commit(message)
        if commit is not None:
            parsed.append(commit)
    return parsed

def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the next release version for commits relative to ``base_version``.

    Before 1.0.0, a breaking change increments the minor version, while a
    feature increments the minor version and other recognized changes
    increment the patch version.
    """
    match = _VERSION_RE.fullmatch(base_version)
    if match is None:
        raise ValueError(f"invalid semantic version: {base_version!r}")

    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch"))

    parsed: list[Commit] = []
    for item in commits:
        commit = item if isinstance(item, Commit) else parse_commit(item)
        if commit is not None:
            parsed.append(commit)

    if not parsed:
        return f"{major}.{minor}.{patch}"

    if any(commit.breaking for commit in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"

    if any(commit.type == "feat" for commit in parsed):
        return f"{major}.{minor + 1}.0"

    if any(commit.type in {"fix", "perf", "revert"} for commit in parsed):
        return f"{major}.{minor}.{patch + 1}"

    return f"{major}.{minor}.{patch}"

def render_changelog(commits: Iterable[str | Commit]) -> str:
    """Render commits as stable, grouped Markdown release notes."""
    parsed: list[Commit] = []
    for item in commits:
        commit = item if isinstance(item, Commit) else parse_commit(item)
        if commit is not None:
            parsed.append(commit)

    groups: list[tuple[str, list[Commit]]] = [
        ("Breaking Changes", [commit for commit in parsed if commit.breaking]),
        (
            "Features",
            [
                commit
                for commit in parsed
                if not commit.breaking and commit.type == "feat"
            ],
        ),
        (
            "Fixes",
            [
                commit
                for commit in parsed
                if not commit.breaking and commit.type in {"fix", "perf", "revert"}
            ],
        ),
        (
            "Other Changes",
            [
                commit
                for commit in parsed
                if not commit.breaking
                and commit.type not in {"feat", "fix", "perf", "revert"}
            ],
        ),
    ]

    sections: list[str] = []
    for title, entries in groups:
        if not entries:
            continue
        lines = [f"## {title}"]
        for commit in sorted(
            entries,
            key=lambda entry: (
                entry.type,
                entry.scope or "",
                entry.subject.casefold(),
                entry.subject,
            ),
        ):
            prefix = f"**{commit.scope}:** " if commit.scope else ""
            lines.append(f"- {prefix}{commit.subject}")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)

# Descriptive aliases for callers that prefer builder-oriented names.
build_next_version = next_version
build_changelog = render_changelog
