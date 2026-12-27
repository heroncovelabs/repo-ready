"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` splits a commit message into its Conventional Commits
  parts: type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE``
  footer(s) and subject.  Messages that do not follow the convention are
  returned with ``conventional=False`` instead of raising.
- :func:`bump_level` and :func:`next_version` derive the next SemVer version
  from a base version and a list of commit messages.  Before 1.0.0 a breaking
  change bumps the minor version (``0.x`` rules) and a feature bumps the minor
  version too; fixes bump the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, bug fixes, other changes.

Everything is pure and deterministic: no clock, no I/O, and the output does
not depend on the order in which commits are supplied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Literal

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

BumpLevel = Literal["major", "minor", "patch"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_RE = re.compile(r"^(?P<token>[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)(?P<value>.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

# Commit types that map to a SemVer bump (besides breaking changes).
_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})

_LEVEL_ORDER: dict[BumpLevel | None, int] = {None: 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first line of the message.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    body: str = ""
    breaking_notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_breaking(self) -> bool:
        return self.breaking or bool(self.breaking_notes)


def _footer_lines(lines: list[str]) -> tuple[tuple[str, ...], list[str]]:
    """Return ``(BREAKING CHANGE notes, remaining body lines)``.

    A ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer starts a note; its
    value continues over following non-blank lines that do not start another
    footer.  Every other line is kept in the body.
    """
    notes: list[list[str]] = []
    body: list[str] = []
    current: list[str] | None = None
    for line in lines:
        match = _BREAKING_FOOTER_RE.match(line)
        if match:
            current = [match.group("value").strip()]
            notes.append(current)
            continue
        if current is not None:
            if not line.strip() or _FOOTER_RE.match(line):
                current = None
                body.append(line)
            else:
                current.append(line.strip())
            continue
        body.append(line)
    texts = tuple(" ".join(part for part in note if part) for note in notes)
    return tuple(text for text in texts if text), body


def _clean_scope(scope: str | None) -> str | None:
    if scope is None or not scope.strip():
        return None
    return scope.strip()


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message according to the Conventional Commits spec."""
    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        # Breaking footers are only recognised for conventional commits, so a
        # free-form message never bumps the version.
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            body="\n".join(rest).strip("\n"),
        )

    notes, body_lines = _footer_lines(rest)
    body = "\n".join(body_lines).strip("\n")
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=_clean_scope(match.group("scope")),
        subject=match.group("subject").strip(),
        breaking=match.group("breaking") is not None,
        body=body,
        breaking_notes=notes,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(messages: Iterable[str]) -> BumpLevel | None:
    """Return the strongest SemVer bump implied by the commit messages.

    ``None`` means no release-worthy commit was found.  Breaking changes give
    ``major``; features give ``minor``; fixes and performance changes give
    ``patch``.  Non-conventional and other-typed commits give nothing.
    """
    best: BumpLevel | None = None
    for message in messages:
        commit = parse_commit(message)
        if not commit.conventional:
            continue
        level: BumpLevel | None
        if commit.is_breaking:
            level = "major"
        elif commit.type in _FEATURE_TYPES:
            level = "minor"
        elif commit.type in _FIX_TYPES:
            level = "patch"
        else:
            level = None
        if _LEVEL_ORDER[level] > _LEVEL_ORDER[best]:
            best = level
    return best


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``base``.

    Standard rules apply from 1.0.0 onwards: breaking -> major, feature ->
    minor, fix -> patch, and the lower fields reset to zero.  While the major
    version is 0 the public API is not yet stable, so a breaking change bumps
    the minor version (``0.x.y`` -> ``0.(x+1).0``) and features and fixes both
    bump the patch version (``0.x.y`` -> ``0.x.(y+1)``).
    If no commit calls for a release the base version is returned unchanged.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(messages)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        if level == "minor":
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


_SECTIONS = (
    "BREAKING CHANGES",
    "Features",
    "Bug Fixes",
    "Other Changes",
)


def _section_for(commit: ConventionalCommit) -> str:
    if commit.is_breaking:
        return _SECTIONS[0]
    if commit.type in _FEATURE_TYPES:
        return _SECTIONS[1]
    if commit.type in _FIX_TYPES:
        return _SECTIONS[2]
    return _SECTIONS[3]


def _entry_sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.raw)


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once, in the first matching section: breaking changes,
    features, bug fixes, then other changes (which also holds non-conventional
    commits).  Empty sections are omitted and entries within a section are
    sorted by scope, subject and raw message, so the output does not depend on
    commit order.  ``date`` is written verbatim when given.
    """
    parse_version(version)  # validate; raises ValueError when malformed
    title = version.strip()
    heading = f"## [{title}]" + (f" - {date}" if date else "")

    groups: dict[str, list[ConventionalCommit]] = {name: [] for name in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        groups[_section_for(commit)].append(commit)

    lines = [heading, ""]
    for name in _SECTIONS:
        entries = sorted(groups[name], key=_entry_sort_key)
        if not entries:
            continue
        lines.append(f"### {name}")
        lines.append("")
        for commit in entries:
            prefix = f"**{commit.scope}:** " if commit.scope else ""
            lines.append(f"- {prefix}{commit.subject}")
            for note in commit.breaking_notes:
                lines.append(f"  - BREAKING CHANGE: {note}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
