"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` turns a commit message into a :class:`Commit` following the
`Conventional Commits 1.0.0 <https://www.conventionalcommits.org/>`_ header
grammar ``type(scope)!: subject`` plus ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footers.  Messages that do not match the grammar are
kept as non-conventional commits instead of being rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` from a base version:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR and a ``fix`` or
  ``perf`` bumps PATCH; any other commit does not trigger a release, so the
  base version is returned unchanged;
- while MAJOR is ``0`` the public API is unstable, so a breaking change only
  bumps MINOR (``0.4.2`` -> ``0.5.0``), never to ``1.0.0``.

``render_release_notes`` produces Markdown grouped as breaking changes,
features, fixes and other changes.  Entries are sorted by scope and subject,
so the output does not depend on the order commits are supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*?)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}

_SECTIONS = (
    ("breaking", "⚠ BREAKING CHANGES"),
    ("features", "Features"),
    ("fixes", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_description``
    holds the ``BREAKING CHANGE`` footer text when one is present.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`.

    Raises ``ValueError`` for an empty or whitespace-only message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    description = _breaking_footer(lines[1:])
    return Commit(
        subject=match["subject"].strip(),
        type=match["type"].lower(),
        scope=match["scope"].strip() if match["scope"] else None,
        breaking=bool(match["bang"]) or description is not None,
        breaking_description=description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    A footer value continues over following lines until a blank line or the
    next footer token.  A footer with no text yields an empty string.
    """
    for index, line in enumerate(lines):
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is None:
            continue
        parts = [footer["text"].strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[Commit | str]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[Commit | str]) -> str | None:
    """Return the strongest SemVer bump (``major``/``minor``/``patch``) or ``None``."""
    level: str | None = None
    for commit in _coerce(commits):
        if commit.breaking:
            return "major"
        if commit.type in _MINOR_TYPES:
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            continue
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Return the version following ``base`` for the given commits.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``; the
    result never carries the prefix.  Raises ``ValueError`` for other input.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def _section_for(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in _MINOR_TYPES:
        return "features"
    if commit.type in _PATCH_TYPES:
        return "fixes"
    return "other"


def _sort_key(commit: Commit) -> tuple[str, str, str, str]:
    scope, subject = commit.scope or "", commit.subject
    return (scope, subject.lower(), subject, commit.type or "")


def _entry(commit: Commit, section: str) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    if section == "other" and commit.type:
        prefix = f"{commit.type}: {prefix}"
    line = f"- {prefix}{commit.subject}"
    if commit.breaking_description:
        line += f"\n  {commit.breaking_description}"
    return line


def render_release_notes(
    version: str, commits: Iterable[Commit | str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears once, in the first matching section: breaking
    changes, features, fixes, then everything else (including
    non-conventional commits).  Empty sections are omitted.
    """
    heading = f"## {version}" + (f" ({date})" if date else "")
    grouped: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        grouped[_section_for(commit)].append(commit)

    blocks = [heading]
    for key, title in _SECTIONS:
        if grouped[key]:
            entries = sorted(grouped[key], key=_sort_key)
            body = "\n".join(_entry(commit, key) for commit in entries)
            blocks.append(f"### {title}\n\n{body}")
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
