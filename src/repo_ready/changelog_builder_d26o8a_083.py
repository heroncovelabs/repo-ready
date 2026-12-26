"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": +(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool
    raw: str


def parse_commit(message: str) -> Commit:
    """Parse one commit message; non-conventional messages are kept as 'other'."""
    text = message.replace("\r\n", "\n").strip()
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    m = _HEADER_RE.match(header)
    note = None
    footer_break = False
    for line in lines[1:]:
        fm = _FOOTER_RE.match(line.strip())
        if fm:
            footer_break = True
            note = fm.group("text").strip() or None
            break
    if not m:
        return Commit("other", None, header, False, None, False, message)
    breaking = bool(m.group("bang")) or footer_break
    return Commit(
        m.group("type").lower(),
        m.group("scope").strip() if m.group("scope") else None,
        m.group("subject").strip(),
        breaking,
        note if footer_break else None,
        True,
        message,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise ValueError(f"invalid version: {version!r}")
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def next_version(base: str, messages: Iterable[str]) -> str:
    """Next version; below 1.0.0 breaking bumps minor and features bump patch."""
    major, minor, patch = parse_version(base)
    commits = [parse_commit(m) for m in messages]
    if not commits:
        return f"{major}.{minor}.{patch}"
    breaking = any(c.breaking for c in commits)
    feat = any(c.type == "feat" for c in commits)
    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}" if (feat or commits) else base
    if breaking:
        return f"{major + 1}.0.0"
    if feat:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _line(c: Commit) -> str:
    scope = f"**{c.scope}:** " if c.scope else ""
    return f"- {scope}{c.subject}"


def render_changelog(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown notes, sorted deterministically."""
    commits = [parse_commit(m) for m in messages]
    breaking = [c for c in commits if c.breaking]
    rest = [c for c in commits if not c.breaking]
    feats = [c for c in rest if c.type == "feat"]
    fixes = [c for c in rest if c.type == "fix"]
    other = [c for c in rest if c.type not in ("feat", "fix")]

    def key(c: Commit):
        return (c.scope or "", c.subject, c.type)

    out = [f"## {version}", ""]
    sections = []
    b_lines = []
    for c in sorted(breaking, key=key):
        s = _line(c)
        if c.breaking_note:
            s += f" — {c.breaking_note}"
        b_lines.append(s)
    sections.append(("Breaking Changes", b_lines))
    sections.append(("Features", [_line(c) for c in sorted(feats, key=key)]))
    sections.append(("Fixes", [_line(c) for c in sorted(fixes, key=key)]))
    sections.append(("Other Changes", [_line(c) for c in sorted(other, key=key)]))
    for title, lines in sections:
        if lines:
            out += [f"### {title}", *lines, ""]
    return "\n".join(out).rstrip("\n") + "\n"
