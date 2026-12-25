"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>\S.*)$")
_FOOTER_RE = re.compile(r"^[A-Za-z][A-Za-z-]*(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    type: str
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_note: Optional[str] = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional ones get conventional=False."""
    text = (message or "").replace("\r\n", "\n").strip()
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if not match:
        return Commit("", None, header, False, None, False)
    note: Optional[str] = None
    current: Optional[List[str]] = None
    for line in lines[1:]:
        m = _BREAKING_RE.match(line)
        if m:
            if current is not None:
                note = note or " ".join(current)
            current = [m.group("text").strip()]
            if note is None:
                note = ""
            continue
        if not line.strip() or _FOOTER_RE.match(line):
            if current is not None:
                note = note or " ".join(current)
                current = None
            continue
        if current is not None:
            current.append(line.strip())
    if current is not None:
        note = note or " ".join(current)
    return Commit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def parse_version(version: str) -> Tuple[int, int, int]:
    match = _VERSION_RE.match((version or "").strip())
    if not match:
        raise ValueError("invalid version: %r" % (version,))
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _coerce(commits: Iterable) -> List[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable) -> str:
    """Return the next version; unchanged if nothing releasable.

    Pre-1.0: breaking bumps minor, features and fixes bump patch.
    """
    major, minor, patch = parse_version(base)
    items = _coerce(commits)
    if any(c.breaking for c in items):
        level = "major"
    elif any(c.type == "feat" for c in items):
        level = "minor"
    elif any(c.type == "fix" for c in items):
        level = "patch"
    else:
        return "%d.%d.%d" % (major, minor, patch)
    if major == 0:
        level = {"major": "minor", "minor": "patch", "patch": "patch"}[level]
    if level == "major":
        return "%d.0.0" % (major + 1)
    if level == "minor":
        return "%d.%d.0" % (major, minor + 1)
    return "%d.%d.%d" % (major, minor, patch + 1)


def render_changelog(version: str, commits: Iterable, date: Optional[str] = None) -> str:
    """Render grouped Markdown notes in a deterministic order."""
    items = _coerce(commits)
    title = "## %s" % version + (" - %s" % date if date else "")
    groups: List[Tuple[str, List[Tuple[str, str, str]]]] = [
        ("Breaking Changes", []),
        ("Features", []),
        ("Fixes", []),
        ("Other Changes", []),
    ]
    for c in items:
        if c.breaking:
            idx, text = 0, c.breaking_note or c.subject
        elif c.type == "feat":
            idx, text = 1, c.subject
        elif c.type == "fix":
            idx, text = 2, c.subject
        else:
            idx, text = 3, c.subject
        line = "- **%s:** %s" % (c.scope, text) if c.scope else "- %s" % text
        groups[idx][1].append((c.scope or "", text, line))
    out = [title]
    for name, entries in groups:
        if not entries:
            continue
        out += ["", "### %s" % name]
        out += [e[2] for e in sorted(entries)]
    return "\n".join(out) + "\n"
