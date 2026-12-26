"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`Commit`;
``next_version`` computes the bumped SemVer string and ``render_changelog``
renders grouped Markdown release notes (breaking changes, features, fixes,
other changes).  Output depends only on the input.  Standard library only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "Commit",
    "parse_commit",
    "bump_level",
    "next_version",
    "render_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE(?::[ \t]*|[ \t]+#?)(?P<text>.*)$")
_OTHER_FOOTER_RE = re.compile(r"^[\w-]+(: | #)")
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    conventional: bool
    body: str = ""


def parse_commit(message: str) -> Commit:
    """Parse ``message``; non-conventional messages get type ``other``."""
    lines = message.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")
    header = lines[0].strip()
    notes: list[list[str]] = []
    body_lines: list[str] = []
    in_note = False
    for line in lines[1:]:
        m = _FOOTER_RE.match(line.strip())
        if m:
            notes.append([m.group("text").strip()])
            in_note = True
        elif in_note and line.strip() and not _OTHER_FOOTER_RE.match(line):
            notes[-1].append(line.strip())
        else:
            in_note = False
            body_lines.append(line)
    body = "\n".join(body_lines).strip()
    joined = [" ".join(p for p in n if p) for n in notes]
    m = _HEADER_RE.match(header)
    if not m:
        return Commit("other", None, header, bool(joined), tuple(n or header for n in joined), False, body)
    subject = m.group("subject").strip()
    final = tuple(n or subject for n in joined)
    bang = bool(m.group("bang"))
    if bang and not final:
        final = (subject,)
    return Commit(
        m.group("type").lower(),
        m.group("scope").strip() if m.group("scope") else None,
        subject,
        bang or bool(final),
        final,
        True,
        body,
    )


def _as_commit(item: Commit | str) -> Commit:
    return item if isinstance(item, Commit) else parse_commit(item)


def _parse_version(base: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match(base.strip())
    if not m:
        raise ValueError(f"invalid semver: {base!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def bump_level(base: str, commits: list[Commit | str]) -> str | None:
    """Return ``major``/``minor``/``patch`` or ``None`` if nothing releasable.

    Pre-1.0 (0.x): breaking changes bump minor; features and fixes bump patch.
    """
    pre_one = _parse_version(base)[0] == 0
    parsed = [_as_commit(c) for c in commits]
    if any(c.breaking for c in parsed):
        return "minor" if pre_one else "major"
    if any(c.conventional and c.type == "feat" for c in parsed):
        return "patch" if pre_one else "minor"
    if any(c.conventional and c.type == "fix" for c in parsed):
        return "patch"
    return None


def next_version(base: str, commits: list[Commit | str]) -> str:
    """Compute the next version; unchanged when nothing is releasable."""
    major, minor, patch = _parse_version(base)
    level = bump_level(base, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _line(scope: str | None, text: str) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"


def render_changelog(version: str, commits: list[Commit | str], date: str | None = None) -> str:
    """Render Markdown release notes with deterministic ordering."""
    parsed = [_as_commit(c) for c in commits]
    title = f"## {version}" + (f" ({date})" if date else "")
    sections = [
        ("Breaking Changes", [_line(c.scope, n) for c in parsed for n in c.breaking_notes]),
        ("Features", [_line(c.scope, c.subject) for c in parsed if c.conventional and c.type == "feat"]),
        ("Fixes", [_line(c.scope, c.subject) for c in parsed if c.conventional and c.type == "fix"]),
        (
            "Other Changes",
            [
                _line(c.scope, c.subject)
                for c in parsed
                if not (c.conventional and c.type in ("feat", "fix"))
            ],
        ),
    ]
    out = [title]
    for name, items in sections:
        if items:
            out += ["", f"### {name}", ""]
            out += sorted(dict.fromkeys(items), key=lambda s: (s.lower(), s))
    return "\n".join(out) + "\n"
