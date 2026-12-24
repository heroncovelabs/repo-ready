"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type, optional
scope, breaking marker (``!`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer) and subject.  Messages that do not follow the convention are still
returned, flagged with ``conventional=False``.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR, a ``fix`` bumps PATCH;
- other types (``docs``, ``chore``, ...) and non-conventional commits do not
  trigger a release, so the base version is returned unchanged;
- before 1.0.0 the public API is not considered stable, so every bump shifts
  one place to the right: a breaking change bumps MINOR and a ``feat`` or
  ``fix`` bumps PATCH.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order).  Each commit appears
once, in the first group it belongs to, and entries within a group are sorted
by scope and subject so the output does not depend on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z-]+(?::[ \t]| #)|BREAKING[ -]CHANGE:)")
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)"
    r"\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, whose
    ``subject`` is the first line of the message verbatim.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None or (match["scope"] is not None and not match["scope"].strip()):
        return ConventionalCommit(type=None, scope=None, subject=header)

    description = _breaking_footer(lines[1:])
    scope = match["scope"].strip() if match["scope"] is not None else None
    return ConventionalCommit(
        type=match["type"].lower(),
        scope=scope,
        subject=match["subject"],
        breaking=bool(match["bang"]) or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or the
    next footer token.  An empty value yields ``""`` (still breaking).
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match["text"].strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    level = -1
    for commit in _coerce(commits):
        if commit.breaking:
            level = max(level, 2)
        elif commit.type == "feat":
            level = max(level, 1)
        elif commit.type == "fix":
            level = max(level, 0)
    return _LEVELS[level] if level >= 0 else None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base`` (``X.Y.Z``, optional ``v``).

    The ``v`` prefix, if any, is preserved.  Pre-1.0 versions shift every
    bump one place to the right (see the module docstring).
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match[name]) for name in ("major", "minor", "patch"))
    level = bump_level(commits)
    if level is None:
        return base.strip()
    if major == 0:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    else:
        patch += 1
    return f"{match['prefix']}{major}.{minor}.{patch}"


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit) -> str:
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if commit.breaking_description:
        text += f"\n  - {commit.breaking_description}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    groups: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        groups[_section_key(commit)].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    out = [heading]
    for key, title in _SECTIONS:
        entries = sorted(
            groups[key],
            key=lambda c: (c.scope or "", c.subject, c.breaking_description or ""),
        )
        if not entries:
            continue
        out += ["", f"### {title}", ""]
        out += [_entry(commit) for commit in entries]
    if len(out) == 1:
        out += ["", "_No notable changes._"]
    return "\n".join(out) + "\n"
