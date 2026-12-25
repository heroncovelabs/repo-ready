"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a raw commit message into a :class:`Commit` following
the `Conventional Commits <https://www.conventionalcommits.org/>`_ grammar::

    <type>[(<scope>)][!]: <subject>

    [body]

    [BREAKING CHANGE: <description>]

Messages that do not match the header grammar are kept as non-conventional
commits so they still appear under "Other Changes".

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps MAJOR, ``feat`` bumps MINOR, ``fix`` bumps PATCH;
- while MAJOR is ``0`` (pre-1.0) a breaking change bumps MINOR instead, since
  the public API is not yet considered stable;
- if no commit warrants a release the base version is returned unchanged.

``render_release_notes`` renders grouped Markdown with sections in a fixed
order (Breaking Changes, Features, Bug Fixes, Other Changes).  Entries within
a section are sorted, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "bump_level",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a raw commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    if not lines:
        return Commit(subject="")
    header, rest = lines[0].strip(), lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header, body=body)

    breaking_note = _breaking_footer(rest)
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
        body=body,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the SemVer level (``major``/``minor``/``patch``) the commits require."""
    level = -1
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = max(level, _LEVELS.index("minor"))
        elif commit.type == "fix":
            level = max(level, _LEVELS.index("patch"))
    return _LEVELS[level] if level >= 0 else None


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base`` (``X.Y.Z``, optional ``v``) for ``commits``."""
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    prefix = match.group("prefix")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{prefix}{major}.{minor}.{patch}"


def render_release_notes(
    version: str, commits: Iterable[Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    groups: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        if commit.breaking:
            groups["breaking"].append(commit)
        elif commit.type in ("feat", "fix"):
            groups[commit.type].append(commit)
        else:
            groups["other"].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    out = [heading, ""]
    for key, title in _SECTIONS:
        entries = sorted(_entry(commit, key) for commit in groups[key])
        if not entries:
            continue
        out.extend([f"### {title}", ""])
        out.extend(entries)
        out.append("")
    if len(out) == 2:
        out.extend(["_No notable changes._", ""])
    return "\n".join(out)


def _entry(commit: Commit, section: str) -> str:
    if section == "other":
        if not commit.conventional:
            return f"- {commit.subject}"
        scope = f"({commit.scope})" if commit.scope else ""
        return f"- {commit.type}{scope}: {commit.subject}"

    scope = f"**{commit.scope}:** " if commit.scope else ""
    line = f"- {scope}{commit.subject}"
    if section == "breaking" and commit.breaking_note:
        line += f"\n  - {commit.breaking_note}"
    return line


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> Release:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return Release(version=version, notes=render_release_notes(version, commits, date))
