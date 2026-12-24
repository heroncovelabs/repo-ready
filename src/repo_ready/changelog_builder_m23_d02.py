"""Conventional Commits parser and deterministic SemVer changelog builder.

Bump rules: breaking -> major, feat -> minor, fix/perf -> patch. Before 1.0
(major == 0) breaking changes bump minor and feat bumps patch. Commits that
are not releasable (docs, chore, non-conventional...) do not bump; if nothing
is releasable the base version is returned unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["Commit", "parse_commit", "parse_version", "next_version", "render_changelog"]

_HEADER_RE = re.compile(r"^([A-Za-z][A-Za-z0-9-]*)(?:\(([^()\r\n]+)\))?(!)?: (\S.*)$")
_FOOTER_RE = re.compile(r"^(BREAKING[ -]CHANGE): (.*\S.*)$")
_VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class Commit:
    type: str | None
    scope: str | None
    breaking: bool
    subject: str
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit message; non-conventional ones get ``type=None``."""
    if not isinstance(message, str):
        raise TypeError("message must be a string")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip() if lines and lines[0].strip() else ""
    note = None
    for line in lines[1:]:
        m = _FOOTER_RE.match(line.strip())
        if m:
            note = m.group(2).strip()
            break
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(None, None, note is not None, header, note, False)
    ctype, scope, bang, subject = match.groups()
    return Commit(ctype.lower(), scope.strip() if scope else None,
                  bool(bang) or note is not None, subject.strip(), note, True)


def parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise ValueError("invalid version: %r" % (version,))
    m = _VERSION_RE.match(version.strip().removeprefix("v"))
    if m is None:
        raise ValueError("invalid version: %r" % (version,))
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _commits(messages: Iterable[str | Commit]) -> list[Commit]:
    return [m if isinstance(m, Commit) else parse_commit(m) for m in messages]


def next_version(base: str, messages: Iterable[str | Commit]) -> str:
    major, minor, patch = parse_version(base)
    level = None  # 3 major, 2 minor, 1 patch
    for c in _commits(messages):
        if c.breaking:
            lv = 3
        elif c.type == "feat":
            lv = 2
        elif c.type in ("fix", "perf"):
            lv = 1
        else:
            continue
        if level is None or lv > level:
            level = lv
    if level is None:
        return "%d.%d.%d" % (major, minor, patch)
    if major == 0 and level > 1:
        level -= 1  # pre-1.0: breaking -> minor, feat -> patch
    if level == 3:
        return "%d.0.0" % (major + 1)
    if level == 2:
        return "%d.%d.0" % (major, minor + 1)
    return "%d.%d.%d" % (major, minor, patch + 1)


def _line(c: Commit, text: str) -> str:
    return "- **%s:** %s" % (c.scope, text) if c.scope else "- %s" % text


def render_changelog(base: str, messages: Iterable[str | Commit]) -> str:
    """Render deterministic Markdown notes for the next release."""
    commits = _commits(messages)
    version = next_version(base, commits)
    breaking = [c for c in commits if c.breaking]
    rest = [c for c in commits if not c.breaking]
    sections = [
        ("Breaking Changes", sorted(_line(c, c.breaking_note or c.subject) for c in breaking)),
        ("Features", sorted(_line(c, c.subject) for c in rest if c.type == "feat")),
        ("Fixes", sorted(_line(c, c.subject) for c in rest if c.type == "fix")),
        ("Other Changes", sorted(
            _line(c, c.subject) if c.conventional else "- %s" % c.subject
            for c in rest if c.type not in ("feat", "fix") and c.subject)),
    ]
    out = ["## %s" % version]
    for title, items in sections:
        if items:
            out += ["", "### %s" % title, ""] + items
    return "\n".join(out) + "\n"
