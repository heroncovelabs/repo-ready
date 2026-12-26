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

FEATURE_TYPES = frozenset({"feat"})
FIX_TYPES = frozenset({"fix"})


@dataclass(frozen=True)
class ParsedCommit:
    """One commit message; ``type`` is None when not conventional."""

    type: str | None
    scope: str | None
    breaking: bool
    subject: str
    breaking_note: str | None = None


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message. Non-conventional messages keep type None."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip() if lines else ""
    note = None
    for line in lines[1:]:
        m = _FOOTER_RE.match(line.strip())
        if m:
            note = m.group("text").strip()
            break
    m = _HEADER_RE.match(header)
    if not m:
        return ParsedCommit(None, None, note is not None, header, note)
    breaking = bool(m.group("bang")) or note is not None
    if note is None and m.group("bang"):
        note = m.group("subject").strip()
    return ParsedCommit(
        m.group("type").lower(),
        m.group("scope").strip() if m.group("scope") else None,
        breaking,
        m.group("subject").strip(),
        note,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if not m:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def next_version(base: str, messages: Iterable[str]) -> str:
    """Compute next version; for 0.x breaking bumps minor, feat bumps patch."""
    major, minor, patch = parse_version(base)
    commits = [parse_commit(m) for m in messages]
    if not commits:
        return f"{major}.{minor}.{patch}"
    breaking = any(c.breaking for c in commits)
    feature = any(c.type in FEATURE_TYPES for c in commits)
    fix = any(c.type in FIX_TYPES for c in commits)
    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch + 1}"
    if breaking:
        return f"{major + 1}.0.0"
    if feature:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _line(c: ParsedCommit, text: str) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{text}"


def render_changelog(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown notes, sorted within groups."""
    groups: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Fixes": [],
        "Other Changes": [],
    }
    for msg in messages:
        c = parse_commit(msg)
        if c.breaking:
            groups["Breaking Changes"].append(_line(c, c.breaking_note or c.subject))
        if c.type in FEATURE_TYPES:
            groups["Features"].append(_line(c, c.subject))
        elif c.type in FIX_TYPES:
            groups["Fixes"].append(_line(c, c.subject))
        elif not c.breaking:
            groups["Other Changes"].append(_line(c, c.subject))
    out = [f"## {version}", ""]
    for title, items in groups.items():
        if items:
            out.append(f"### {title}")
            out.extend(sorted(items))
            out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
