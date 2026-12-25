"""Parse Conventional Commits and build deterministic SemVer release notes.

Pure standard library. The module offers three building blocks:

- ``parse_commit`` turns a raw commit message into a ``Commit``: type,
  optional scope, ``!`` breaking marker, ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer and subject. Messages whose header does not
  follow ``type(scope)!: subject`` are kept as non-conventional commits.
- ``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base
  version and a commit list. Breaking changes bump major, ``feat`` bumps
  minor, ``fix`` and ``perf`` bump patch; anything else leaves the version
  unchanged. Before 1.0.0 the public API is unstable, so every bump shifts
  down one level: breaking changes bump minor and features bump patch.
- ``render_release_notes`` renders Markdown grouped into Breaking Changes,
  Features, Bug Fixes and Other Changes (in that order). Entries are sorted
  by scope then subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<breaking>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(?P<prefix>v?)(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message; ``type`` is ``None`` for non-conventional ones."""

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None

    @property
    def section(self) -> str:
        if self.breaking:
            return "breaking"
        if self.type == "feat":
            return "feat"
        if self.type == "fix":
            return "fix"
        return "other"


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` when absent."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> Commit:
    """Parse a raw commit message into a ``Commit``."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    note = _breaking_footer(lines[1:])
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=match.group("scope").strip() if match.group("scope") else None,
        breaking=bool(match.group("breaking")) or note is not None,
        breaking_note=note or None,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for ``X.Y.Z`` or ``vX.Y.Z``."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups()[1:])
    return major, minor, patch


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the strongest bump the commits require, ignoring 0.x rules."""
    level = None
    for commit in commits:
        if commit.breaking:
            return MAJOR
        if commit.type == "feat":
            level = MINOR
        elif commit.type in _PATCH_TYPES and level is None:
            level = PATCH
    return level


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Compute the next version after ``base`` for the given commits.

    Raw strings are parsed with ``parse_commit``. A leading ``v`` on ``base``
    is preserved. Returns ``base`` unchanged when no commit is releasable.
    """
    parsed = [parse_commit(c) if isinstance(c, str) else c for c in commits]
    major, minor, patch = parse_version(base)
    level = bump_level(parsed)
    if level is None:
        return base.strip()

    if major == 0:
        level = MINOR if level == MAJOR else PATCH

    if level == MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == MINOR:
        minor, patch = minor + 1, 0
    else:
        patch += 1
    prefix = "v" if base.strip().startswith("v") else ""
    return f"{prefix}{major}.{minor}.{patch}"


def _entry(commit: Commit) -> str:
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if commit.breaking and commit.breaking_note:
        text += f" ({commit.breaking_note})"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[Commit | str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty messages are skipped and empty sections are omitted.
    """
    grouped: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for raw in commits:
        commit = parse_commit(raw) if isinstance(raw, str) else raw
        if commit.subject:
            grouped[commit.section].append(commit)

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading]
    for key, title in _SECTIONS:
        entries = sorted(grouped[key], key=lambda c: (c.scope or "", c.subject))
        if not entries:
            continue
        out.extend(["", f"### {title}", ""])
        out.extend(_entry(commit) for commit in entries)
    return "\n".join(out) + "\n"
