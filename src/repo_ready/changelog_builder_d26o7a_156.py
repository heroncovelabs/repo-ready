"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

SECTIONS = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message."""

    raw: str
    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit message; non-conventional ones keep type None."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    m = _HEADER_RE.match(header)
    if not m:
        return Commit(raw=message, type=None, scope=None, subject=header)
    note = None
    for line in lines[1:]:
        fm = _FOOTER_RE.match(line.strip())
        if fm:
            note = fm.group("text").strip() or m.group("subject").strip()
            break
    breaking = bool(m.group("bang")) or note is not None
    if note is None and breaking:
        note = m.group("subject").strip()
    scope = m.group("scope")
    return Commit(
        raw=message,
        type=m.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=m.group("subject").strip(),
        breaking=breaking,
        breaking_note=note,
    )


def parse_commits(messages: Iterable[str]) -> list[Commit]:
    return [parse_commit(m) for m in messages]


def _parse_version(version: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if not m:
        raise ValueError(f"invalid semver version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Next version. Pre-1.0: breaking bumps minor, features/fixes bump patch."""
    major, minor, patch = _parse_version(base)
    parsed = [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
    breaking = any(c.breaking for c in parsed)
    feat = any(c.type == "feat" for c in parsed)
    fix = any(c.type == "fix" for c in parsed)
    if not (breaking or feat or fix):
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if breaking:
        return f"{major + 1}.0.0"
    if feat:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _line(c: Commit, text: str) -> str:
    return f"- **{c.scope}:** {text}" if c.scope else f"- {text}"


def render_changelog(version: str, commits: Iterable[Commit | str]) -> str:
    """Render grouped Markdown notes; entries sorted for determinism."""
    parsed = [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
    groups: dict[str, list[str]] = {s: [] for s in SECTIONS}
    for c in parsed:
        if not c.subject:
            continue
        if c.breaking:
            groups[SECTIONS[0]].append(_line(c, c.breaking_note or c.subject))
        if c.type == "feat":
            groups[SECTIONS[1]].append(_line(c, c.subject))
        elif c.type == "fix":
            groups[SECTIONS[2]].append(_line(c, c.subject))
        else:
            groups[SECTIONS[3]].append(_line(c, c.subject))
    out = [f"## {version}"]
    for s in SECTIONS:
        if groups[s]:
            out += ["", f"### {s}", ""]
            out += sorted(set(groups[s]))
    return "\n".join(out) + "\n"
