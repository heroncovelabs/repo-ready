"""Conventional Commits parser and deterministic SemVer changelog builder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>\S.*)$")
_VERSION = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")

PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ParsedCommit:
    type: str | None
    scope: str | None
    breaking: bool
    subject: str
    breaking_notes: tuple[str, ...] = ()
    conventional: bool = True


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message; non-conventional ones get ``conventional=False``."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip()
    notes = tuple(
        m.group("text").strip()
        for m in (_BREAKING_FOOTER.match(line.strip()) for line in lines[1:])
        if m
    )
    match = _HEADER.match(header)
    if not match:
        return ParsedCommit(None, None, False, header, notes, False)
    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope and scope.strip() else None,
        breaking=bool(match.group("bang")) or bool(notes),
        subject=match.group("subject").strip(),
        breaking_notes=notes,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a string")
    m = _VERSION.match(version.strip())
    if not m:
        raise ValueError(f"invalid version: {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _coerce(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the next SemVer version.

    Breaking -> major (minor while 0.x); feat -> minor (patch while 0.x);
    fix/perf -> patch. Other commits do not bump the version.
    """
    major, minor, patch = parse_version(base)
    parsed = _coerce(commits)
    pre_one = major == 0
    if any(c.breaking for c in parsed):
        level = "minor" if pre_one else "major"
    elif any(c.conventional and c.type == "feat" for c in parsed):
        level = "patch" if pre_one else "minor"
    elif any(c.conventional and c.type in PATCH_TYPES for c in parsed):
        level = "patch"
    else:
        return f"{major}.{minor}.{patch}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(c: ParsedCommit, text: str) -> str:
    return f"**{c.scope}:** {text}" if c.scope else text


def render_changelog(version: str, commits: Iterable[str | ParsedCommit], date: str | None = None) -> str:
    """Render grouped Markdown notes: breaking, features, fixes, other."""
    parse_version(version)
    sections: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Fixes": [],
        "Other Changes": [],
    }
    for c in _coerce(commits):
        if c.breaking:
            for text in c.breaking_notes or (c.subject,):
                sections["Breaking Changes"].append(_entry(c, text))
        if c.conventional and c.type == "feat":
            sections["Features"].append(_entry(c, c.subject))
        elif c.conventional and c.type == "fix":
            sections["Fixes"].append(_entry(c, c.subject))
        elif not c.breaking:
            label = f"{c.type}: {c.subject}" if c.conventional else c.subject
            sections["Other Changes"].append(_entry(c, label) if c.conventional else label)
    title = f"## {version.strip()}" + (f" - {date}" if date else "")
    out = [title]
    for name, items in sections.items():
        if items:
            out += ["", f"### {name}", ""]
            out += [f"- {i}" for i in sorted(set(items))]
    return "\n".join(out) + "\n"
