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
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE(?::[ \t]*|[ \t]+#)(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message; ``type`` is None if non-conventional."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    raw: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message. Never raises for non-conventional text."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip() if lines else ""
    notes: list[str] = []
    for line in lines[1:]:
        m = _FOOTER_RE.match(line.strip())
        if m:
            notes.append(m.group("text").strip())
    m = _HEADER_RE.match(header)
    if not m:
        return ParsedCommit(None, None, header, bool(notes), tuple(notes), message)
    scope = m.group("scope")
    return ParsedCommit(
        m.group("type").lower(),
        scope.strip() if scope and scope.strip() else None,
        m.group("subject").strip(),
        bool(m.group("bang")) or bool(notes),
        tuple(notes),
        message,
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    return [parse_commit(m) for m in messages]


def _parse_version(version: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if not m:
        raise ValueError(f"invalid semver version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def next_version(base: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Return next version. Unchanged if no commit is releasable.

    >=1.0: breaking->major, feat->minor, fix->patch.
    0.x: breaking->minor, feat/fix->patch.
    """
    major, minor, patch = _parse_version(base)
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    breaking = any(c.breaking for c in parsed)
    feat = any(c.type == "feat" for c in parsed)
    fix = any(c.type == "fix" for c in parsed)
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


def _entry(c: ParsedCommit) -> str:
    prefix = f"**{c.scope}:** " if c.scope else ""
    return f"- {prefix}{c.subject}"


def render_release_notes(version: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Render grouped Markdown notes; entries sorted for determinism."""
    parsed = [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]
    groups: dict[str, list[str]] = {t: [] for t in GROUP_TITLES}
    for c in parsed:
        if c.breaking:
            if c.breaking_notes:
                for n in c.breaking_notes:
                    groups[GROUP_TITLES[0]].append(
                        f"- {n}" if n else _entry(c)
                    )
            else:
                groups[GROUP_TITLES[0]].append(_entry(c))
        if c.type == "feat":
            groups["Features"].append(_entry(c))
        elif c.type == "fix":
            groups["Fixes"].append(_entry(c))
        elif not c.breaking:
            groups["Other Changes"].append(_entry(c))
        elif c.type not in ("feat", "fix"):
            pass
    out = [f"## {version}"]
    for title in GROUP_TITLES:
        items = sorted(set(groups[title]))
        if items:
            out += ["", f"### {title}", "", *items]
    return "\n".join(out) + "\n"
