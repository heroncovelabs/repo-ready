"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (``!`` after the
type/scope or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).
Messages that do not follow the convention are kept as non-conventional
commits instead of being rejected.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR, a ``fix`` bumps
  PATCH, and any other commit does not trigger a release;
- before 1.0.0 (``0.y.z``) every bump shifts down one level, as the public
  API is not yet stable: breaking changes bump MINOR and features and fixes
  bump PATCH.

``render_release_notes`` produces grouped Markdown ordered as breaking
changes, features, fixes and other changes.  Entries within a group are
sorted, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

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
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #|BREAKING[ -]CHANGE: )"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the ``BREAKING CHANGE`` footer text when one is present.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = (match.group("scope") or "").strip() or None
    breaking_note = _breaking_footer(lines[1:])
    return Commit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope,
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit], *, pre_1_0: bool = False) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    With ``pre_1_0`` the level is shifted down one step (major becomes
    minor, minor becomes patch), following the ``0.y.z`` rules.
    """
    rank = -1
    for commit in commits:
        if commit.breaking:
            rank = max(rank, 2)
        elif commit.type == "feat":
            rank = max(rank, 1)
        elif commit.type == "fix":
            rank = max(rank, 0)
    if rank < 0:
        return None
    if pre_1_0:
        rank = max(rank - 1, 0)
    return _LEVELS[rank]


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following *base_version* given *commits*.

    *base_version* is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is dropped from the result.  When no commit warrants a release the
    base version is returned unchanged.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    level = bump_level(commits, pre_1_0=major == 0)
    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[Commit], *, date: str | None = None) -> str:
    """Render grouped Markdown release notes for *version*.

    Breaking commits are listed only under breaking changes, described by
    their footer text when present.  Empty groups are omitted.
    """
    groups: dict[str, list[str]] = {
        "⚠ BREAKING CHANGES": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in commits:
        if commit.breaking:
            groups["⚠ BREAKING CHANGES"].append(_entry(commit.scope, commit.breaking_note or commit.subject))
        elif commit.type == "feat":
            groups["Features"].append(_entry(commit.scope, commit.subject))
        elif commit.type == "fix":
            groups["Bug Fixes"].append(_entry(commit.scope, commit.subject))
        elif commit.conventional:
            label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            groups["Other Changes"].append(_entry(label, commit.subject))
        else:
            groups["Other Changes"].append(_entry(None, commit.subject))

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for title, entries in groups.items():
        if entries:
            lines += ["", f"### {title}", ""]
            lines += sorted(entries)
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def _entry(label: str | None, text: str) -> str:
    return f"- **{label}:** {text}" if label else f"- {text}"


def build_release(base_version: str, messages: Iterable[str], *, date: str | None = None) -> Release:
    """Parse *messages* and compute the next version and its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return Release(version=version, notes=render_release_notes(version, commits, date=date))
