"""Conventional Commits parsing and deterministic changelog generation."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][\w-]*)(?:\((?P<scope>[^)]*)\))?"
    r"(?P<breaking>!)?:\s*(?P<subject>\S.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")

@dataclass(frozen=True)
class Commit:
    """A parsed Conventional Commit."""

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    raw: str = ""

    @property
    def is_breaking(self) -> bool:
        return self.breaking

def parse_commit(message: str) -> Commit | None:
    """Parse a commit message, returning ``None`` if it is not conventional."""
    lines = message.strip().splitlines()
    if not lines:
        return None

    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None

    breaking = bool(match.group("breaking"))
    for line in lines[1:]:
        if re.match(r"^\s*BREAKING[- ]CHANGE\s*:", line, re.IGNORECASE):
            breaking = True
            break

    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope and scope.strip() else None,
        subject=match.group("subject").strip(),
        breaking=breaking,
        raw=message,
    )

def parse_commits(messages: Iterable[str]) -> list[Commit]:
    """Parse conventional messages and ignore non-conventional messages."""
    return [
        commit
        for message in messages
        if (commit := parse_commit(message)) is not None
    ]

def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the next semantic version implied by *commits*.

    On pre-1.0 versions, breaking changes increment the minor component and
    features/fixes increment the patch component.
    """
    match = _VERSION_RE.fullmatch(base.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {base!r}")

    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch"))
    parsed = [
        commit if isinstance(commit, Commit) else parse_commit(commit)
        for commit in commits
    ]
    parsed = [commit for commit in parsed if commit is not None]

    if any(commit.breaking for commit in parsed):
        if major == 0:
            minor += 1
            patch = 0
        else:
            major += 1
            minor = patch = 0
    elif any(commit.type == "feat" for commit in parsed):
        if major == 0:
            patch += 1
        else:
            minor += 1
            patch = 0
    elif any(commit.type == "fix" for commit in parsed):
        patch += 1

    return f"{major}.{minor}.{patch}"

def render_changelog(commits: Iterable[str | Commit]) -> str:
    """Render deterministic grouped Markdown release notes."""
    parsed = [
        commit if isinstance(commit, Commit) else parse_commit(commit)
        for commit in commits
    ]
    parsed = [commit for commit in parsed if commit is not None]

    groups: dict[str, list[Commit]] = {
        "Breaking Changes": [],
        "Features": [],
        "Fixes": [],
        "Other Changes": [],
    }
    for commit in parsed:
        if commit.breaking:
            group = "Breaking Changes"
        elif commit.type == "feat":
            group = "Features"
        elif commit.type == "fix":
            group = "Fixes"
        else:
            group = "Other Changes"
        groups[group].append(commit)

    output: list[str] = []
    for title, entries in groups.items():
        if not entries:
            continue
        entries.sort(
            key=lambda commit: (
                commit.scope or "",
                commit.subject.casefold(),
                commit.subject,
            )
        )
        output.extend((f"## {title}", ""))
        for commit in entries:
            scope = f"**{commit.scope}:** " if commit.scope else ""
            output.append(f"- {scope}{commit.subject}")
        output.append("")

    return "\n".join(output).rstrip() + ("\n" if output else "")

parse_conventional_commit = parse_commit
calculate_next_version = next_version
build_changelog = render_changelog
render_release_notes = render_changelog
