"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE(?::[ \t]*|[ \t]+#)(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse one commit message; non-conventional ones keep conventional=False."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip() if lines and lines[0].strip() else ""
    m = _HEADER_RE.match(header)
    if not m:
        return Commit(None, None, header, False, None, False)
    note = None
    for line in lines[1:]:
        f = _FOOTER_RE.match(line.strip())
        if f:
            note = f.group("text").strip() or m.group("subject").strip()
            break
    scope = m.group("scope")
    scope = scope.strip() if scope is not None else None
    return Commit(
        m.group("type").lower(),
        scope or None,
        m.group("subject").strip(),
        bool(m.group("bang")) or note is not None,
        note,
        True,
    )


def parse_commits(messages) -> list[Commit]:
    return [parse_commit(m) for m in messages]


def _parse_version(version: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if not m:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def next_version(base: str, commits) -> str:
    """Next version; before 1.0 breaking bumps minor and features bump patch."""
    major, minor, patch = _parse_version(base)
    parsed = [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
    breaking = any(c.breaking for c in parsed)
    feat = any(c.type == "feat" for c in parsed)
    fix = any(c.type in ("fix", "perf") for c in parsed)
    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feat or fix:
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch}"
    if breaking:
        return f"{major + 1}.0.0"
    if feat:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _line(c: Commit, text: str) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{text}"


def render_changelog(version: str, commits) -> str:
    """Render grouped Markdown notes; order within groups is deterministic."""
    parsed = [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
    groups: dict[str, list[str]] = {t: [] for t in GROUP_TITLES}
    for c in parsed:
        if not c.subject:
            continue
        if c.breaking:
            groups["Breaking Changes"].append(_line(c, c.breaking_note or c.subject))
        if c.type == "feat":
            groups["Features"].append(_line(c, c.subject))
        elif c.type in ("fix", "perf"):
            groups["Fixes"].append(_line(c, c.subject))
        else:
            groups["Other Changes"].append(_line(c, c.subject))
    out = [f"## {version}"]
    for title in GROUP_TITLES:
        items = sorted(set(groups[title]), key=lambda s: (s.lower(), s))
        if items:
            out += ["", f"### {title}", *items]
    return "\n".join(out) + "\n"
