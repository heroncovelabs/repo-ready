"""Conventional Commits parser and deterministic SemVer changelog builder.

Pure standard library. Pre-1.0 (0.x) rules: breaking changes bump minor,
features and fixes bump patch. From 1.0.0: breaking -> major, feat -> minor,
fix -> patch. Other commits do not change the version.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_changelog",
]

_HEADER_RE = re.compile(r"^([A-Za-z]+)(?:\(([^()\r\n]+)\))?(!)?: (\S.*)$")
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (\S.*)$")
_VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class ParsedCommit:
    type: str
    scope: str | None
    subject: str
    breaking: bool
    conventional: bool
    breaking_note: str | None = None


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message; non-conventional ones get type ``other``."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    note = None
    for line in lines[1:]:
        found = _FOOTER_RE.match(line.strip())
        if found:
            note = found.group(1).strip()
            break
    if match is None:
        return ParsedCommit("other", None, header, note is not None, False, note)
    ctype, scope, bang, subject = match.groups()
    return ParsedCommit(
        ctype.lower(), scope, subject.strip(), bool(bang) or note is not None, True, note
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``X.Y.Z`` (optional leading ``v``); raise ValueError otherwise."""
    if not isinstance(version, str):
        raise ValueError(f"invalid version: {version!r}")
    text = version[1:] if version.startswith("v") else version
    match = _VERSION_RE.match(text)
    if match is None:
        raise ValueError(f"invalid version: {version!r}")
    major, minor, patch = (int(p) for p in match.groups())
    return major, minor, patch


def _parsed(commits: Iterable[object]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]  # type: ignore[arg-type]


def next_version(base: str, commits: Iterable[object]) -> str:
    """Return the next version string (without ``v``) for the commits."""
    major, minor, patch = parse_version(base)
    parsed = _parsed(commits)
    if any(c.breaking for c in parsed):
        level = "major"
    elif any(c.type == "feat" for c in parsed):
        level = "minor"
    elif any(c.type == "fix" for c in parsed):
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


def _line(c: ParsedCommit, text: str) -> str:
    return f"- **{c.scope}:** {text}" if c.scope else f"- {text}"


def render_changelog(version: str, commits: Iterable[object]) -> str:
    """Render deterministic Markdown notes: breaking, features, fixes, other."""
    parsed = _parsed(commits)
    sections = [
        ("Breaking Changes", sorted(
            {_line(c, c.breaking_note or c.subject) for c in parsed if c.breaking}
        )),
        ("Features", sorted(
            {_line(c, c.subject) for c in parsed if c.type == "feat" and not c.breaking}
        )),
        ("Fixes", sorted(
            {_line(c, c.subject) for c in parsed if c.type == "fix" and not c.breaking}
        )),
        ("Other Changes", sorted(
            {_line(c, c.subject) for c in parsed
             if c.type not in ("feat", "fix") and not c.breaking}
        )),
    ]
    out = [f"## {version}", ""]
    for title, items in sections:
        if items:
            out.append(f"### {title}")
            out.append("")
            out.extend(items)
            out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
