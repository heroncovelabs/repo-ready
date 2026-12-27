"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>\S.*)$")
_VERSION = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ParsedCommit:
    type: str | None
    scope: str | None
    breaking: bool
    subject: str
    breaking_notes: tuple[str, ...] = ()
    conventional: bool = True


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message. Non-conventional headers yield conventional=False."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    lines = message.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")
    header = lines[0].strip()
    if not header:
        raise ValueError("commit message must not be empty")
    notes = tuple(
        m.group("text").strip()
        for m in (_BREAKING_FOOTER.match(line.strip()) for line in lines[1:])
        if m
    )
    match = _HEADER.match(header)
    if not match:
        return ParsedCommit(None, None, bool(notes), header, notes, False)
    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope and scope.strip() else None,
        breaking=bool(match.group("bang")) or bool(notes),
        subject=match.group("subject").strip(),
        breaking_notes=notes,
    )


def _parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a string")
    m = _VERSION.match(version.strip())
    if not m:
        raise ValueError(f"invalid SemVer version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _as_parsed(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Next SemVer from base and commits.

    >=1.0: breaking -> major, feat -> minor, fix -> patch.
    0.x:   breaking -> minor, feat/fix -> patch.
    No feat/fix/breaking commits: the base version is returned unchanged.
    """
    major, minor, patch = _parse_version(base)
    parsed = _as_parsed(commits)
    if any(c.breaking for c in parsed):
        level = "major"
    elif any(c.conventional and c.type == "feat" for c in parsed):
        level = "minor"
    elif any(c.conventional and c.type == "fix" for c in parsed):
        level = "patch"
    else:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        level = {"major": "minor", "minor": "patch", "patch": "patch"}[level]
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ParsedCommit, text: str) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{text}"


def render_changelog(version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Render grouped Markdown notes: breaking, features, fixes, other."""
    _parse_version(version)
    sections: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Fixes": [],
        "Other Changes": [],
    }
    for c in _as_parsed(commits):
        if c.breaking:
            for text in c.breaking_notes or (c.subject,):
                sections["Breaking Changes"].append(_entry(c, text))
        elif c.conventional and c.type == "feat":
            sections["Features"].append(_entry(c, c.subject))
        elif c.conventional and c.type == "fix":
            sections["Fixes"].append(_entry(c, c.subject))
        else:
            sections["Other Changes"].append(_entry(c, c.subject))
    out = [f"## {version.strip().lstrip('v')}"]
    for title, items in sections.items():
        if items:
            out += ["", f"### {title}", ""] + sorted(set(items))
    return "\n".join(out) + "\n"
