"""Conventional Commits parser and deterministic SemVer changelog builder.

Pure standard library.

- :func:`parse_commit` splits a commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages whose header does not follow the Conventional Commits
  grammar are kept with ``conventional=False`` and their first line as subject.
- :func:`bump_level` and :func:`next_version` derive the SemVer bump from a
  list of commit messages.  Breaking changes bump major, ``feat`` bumps minor,
  ``fix``/``perf`` bump patch; any other commit does not trigger a release.
  Before 1.0.0 every bump is shifted down one level (breaking -> minor,
  ``feat`` -> patch, ``fix`` -> patch), so ``0.x`` never jumps to ``1.0.0``.
- :func:`render_release_notes` renders Markdown grouped as Breaking Changes,
  Features, Bug Fixes and Other Changes.  Entries are sorted by scope then
  subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "ParsedCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_PATCH_TYPES = frozenset({"fix", "perf"})
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One commit message split into its Conventional Commits parts."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def _breaking_note(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joined up to the next footer or blank line."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if not match:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            continuation = continuation.strip()
            if not continuation or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation)
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit ``message`` into a :class:`ParsedCommit`."""
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if not match:
        return ParsedCommit(
            type=None, scope=None, subject=header, breaking=False, breaking_note=None, conventional=False
        )
    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def bump_level(messages: Iterable[str]) -> str | None:
    """Return the SemVer bump implied by ``messages``, or ``None`` if no release."""
    level = None
    for commit in map(parse_commit, messages):
        if commit.breaking:
            return MAJOR
        if commit.type == "feat":
            level = MINOR
        elif commit.type in _PATCH_TYPES and level is None:
            level = PATCH
    return level


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following ``base`` (``X.Y.Z``) after ``messages``.

    Returns ``base`` unchanged when no commit triggers a release.
    """
    match = _VERSION_RE.match(base)
    if not match:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))
    level = bump_level(messages)
    if major == 0 and level is not None:
        level = MINOR if level == MAJOR else PATCH
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ParsedCommit) -> str:
    text = commit.subject
    if commit.breaking_note:
        text = f"{text}: {commit.breaking_note}"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version`` from ``messages``."""
    grouped: dict[str, list[ParsedCommit]] = {name: [] for name in _SECTIONS}
    for commit in map(parse_commit, messages):
        if commit.subject:
            grouped[_section(commit)].append(commit)
    blocks = [f"## {version}"]
    for name in _SECTIONS:
        commits = sorted(grouped[name], key=lambda c: (c.scope or "", c.subject, c.breaking_note or ""))
        if commits:
            blocks.append(f"### {name}\n\n" + "\n".join(_entry(commit) for commit in commits))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
