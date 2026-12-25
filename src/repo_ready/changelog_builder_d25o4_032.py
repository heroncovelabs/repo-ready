"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$")

SECTION_BREAKING = "Breaking Changes"
SECTION_FEATURES = "Features"
SECTION_FIXES = "Bug Fixes"
SECTION_OTHER = "Other Changes"


@dataclass(frozen=True)
class Commit:
    """A parsed commit message."""

    raw: str
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_notes: Tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional messages yield type None."""
    text = message.replace("\r\n", "\n").strip()
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    match = _HEADER_RE.match(header)

    notes = []
    current: Optional[list] = None
    for line in lines[1:]:
        m = _FOOTER_BREAKING_RE.match(line)
        if m:
            current = [m.group("text").strip()]
            notes.append(current)
        elif current is not None and re.match(r"^\s+\S", line):
            current.append(line.strip())
        else:
            current = None
    note_texts = tuple(" ".join(p for p in n if p) for n in notes)

    if not match:
        return Commit(
            raw=message,
            type=None,
            scope=None,
            subject=header,
            breaking=bool(note_texts),
            breaking_notes=note_texts,
        )
    scope = match.group("scope")
    return Commit(
        raw=message,
        type=match.group("type").lower(),
        scope=scope.strip() if scope and scope.strip() else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(note_texts),
        breaking_notes=note_texts,
    )


def parse_version(version: str) -> Tuple[int, int, int]:
    m = _SEMVER_RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _as_commits(commits: Iterable) -> list:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(base_version: str, commits: Iterable) -> Optional[str]:
    """Return 'major', 'minor', 'patch' or None for the given commits."""
    major = parse_version(base_version)[0]
    parsed = _as_commits(commits)
    if any(c.breaking for c in parsed):
        level = "major"
    elif any(c.type == "feat" for c in parsed):
        level = "minor"
    elif any(c.type == "fix" for c in parsed):
        level = "patch"
    else:
        return None
    if major == 0:
        # Pre-1.0: breaking changes bump minor, features bump patch.
        return {"major": "minor", "minor": "patch", "patch": "patch"}[level]
    return level


def next_version(base_version: str, commits: Iterable) -> str:
    """Compute the next SemVer version; unchanged if nothing is releasable."""
    major, minor, patch = parse_version(base_version)
    level = bump_level(base_version, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(c: Commit) -> str:
    prefix = f"**{c.scope}:** " if c.scope else ""
    return f"- {prefix}{c.subject}"


def render_changelog(
    version: str, commits: Iterable, date: Optional[str] = None
) -> str:
    """Render deterministic Markdown release notes."""
    parsed = _as_commits(commits)
    heading = f"## {version}" + (f" ({date})" if date else "")

    breaking = []
    for c in parsed:
        if c.breaking:
            for note in c.breaking_notes or (c.subject,):
                scope = f"{c.scope}: " if c.scope else ""
                breaking.append(f"- {scope}{note}")
    features = [_entry(c) for c in parsed if c.type == "feat"]
    fixes = [_entry(c) for c in parsed if c.type == "fix"]
    other = []
    for c in parsed:
        if c.type in ("feat", "fix"):
            continue
        if c.type is None:
            if c.subject:
                other.append(f"- {c.subject}")
        else:
            other.append(f"- {c.type}: " + _entry(c)[2:])

    out = [heading]
    for title, items in (
        (SECTION_BREAKING, breaking),
        (SECTION_FEATURES, features),
        (SECTION_FIXES, fixes),
        (SECTION_OTHER, other),
    ):
        if items:
            out.append("")
            out.append(f"### {title}")
            out.append("")
            out.extend(sorted(dict.fromkeys(items)))
    return "\n".join(out) + "\n"


def build_release(
    base_version: str, messages: Sequence[str], date: Optional[str] = None
) -> Tuple[str, str]:
    """Return (next_version, markdown notes) for the given messages."""
    commits = [parse_commit(m) for m in messages]
    version = next_version(base_version, commits)
    return version, render_changelog(version, commits, date)
