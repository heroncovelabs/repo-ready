"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` splits a commit message into type, optional scope,
  breaking marker (``!`` or a ``BREAKING CHANGE`` footer), subject, body and
  footers.  Messages that do not follow the Conventional Commits header format
  are returned with ``conventional=False`` and are never breaking.
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list.  ``feat`` bumps the minor and ``fix`` the patch; any
  breaking change bumps the major.  Pre-1.0 (``0.x.y``) uses the common
  convention: breaking changes bump the minor, ``feat`` and ``fix`` bump the
  patch, and the major stays at ``0``.
- :func:`render_release_notes` groups commits into Markdown sections in the
  order *Breaking Changes*, *Features*, *Fixes*, *Other Changes*.
- :func:`build_release` combines the above into a :class:`Release`.

Everything is pure and deterministic: no clock, no I/O.  Output depends only
on the inputs, and commits keep the order they were given in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ParsedCommit",
    "Release",
    "parse_commit",
    "parse_version",
    "format_version",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]+| #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")

# Section keys in rendering order.
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, and
    ``subject`` holds the first line of the message in that case.  ``type`` is
    lower-cased.  ``breaking_notes`` holds the values of ``BREAKING CHANGE``
    footers.
    """

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    body: str = ""
    footers: tuple[tuple[str, str], ...] = ()
    breaking_notes: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class Release:
    """The result of :func:`build_release`."""

    version: str
    previous_version: str
    bump: Optional[str]
    notes: str


def _split_blocks(lines: Sequence[str]) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message (subject, optional body and footers)."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    first = lines[0].rstrip()
    match = _HEADER_RE.match(first)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=first.strip(),
            breaking=False,
        )

    blocks = _split_blocks(lines[1:])
    body_blocks: list[list[str]] = []
    footers: list[tuple[str, str]] = []
    in_footers = False
    for block in blocks:
        if not in_footers and _FOOTER_RE.match(block[0].rstrip()):
            in_footers = True
        if not in_footers:
            body_blocks.append(block)
            continue
        for line in block:
            footer = _FOOTER_RE.match(line.rstrip())
            if footer is not None:
                footers.append((footer.group("token"), footer.group("value").rstrip()))
            elif footers:
                # Continuation line of the previous footer value.
                token, value = footers[-1]
                footers[-1] = (token, f"{value}\n{line.strip()}")
            else:  # pragma: no cover - guarded by the block check above
                body_blocks.append([line])

    breaking_notes = tuple(
        value for token, value in footers if token in _BREAKING_TOKENS
    )
    body = "\n\n".join("\n".join(block) for block in body_blocks)
    scope = match.group("scope")
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or bool(breaking_notes),
        body=body,
        footers=tuple(footers),
        breaking_notes=breaking_notes,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def format_version(parts: tuple[int, int, int]) -> str:
    return "{}.{}.{}".format(*parts)


_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}


def _bump_for(commits: Iterable[ParsedCommit]) -> Optional[str]:
    bump: Optional[str] = None
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            level: Optional[str] = "major"
        elif commit.type == "feat":
            level = "minor"
        elif commit.type == "fix":
            level = "patch"
        else:
            level = None
        if _RANK[level] > _RANK[bump]:
            bump = level
    return bump


def _as_commits(commits: Iterable[object]) -> list[ParsedCommit]:
    parsed: list[ParsedCommit] = []
    for commit in commits:
        if isinstance(commit, ParsedCommit):
            parsed.append(commit)
        elif isinstance(commit, str):
            parsed.append(parse_commit(commit))
        else:
            raise TypeError(f"expected commit message str or ParsedCommit, got {type(commit).__name__}")
    return parsed


def next_version(base: str, commits: Iterable[object]) -> str:
    """Return the next SemVer version for ``base`` given ``commits``.

    ``commits`` may hold raw messages or :class:`ParsedCommit` objects.  When
    no commit calls for a release (no ``feat``, ``fix`` or breaking change),
    ``base`` is returned unchanged.

    For ``0.x.y`` bases: breaking -> ``0.(x+1).0``; ``feat``/``fix`` ->
    ``0.x.(y+1)``.  The major version is never raised past ``0`` by
    breaking changes, so ``1.0.0`` remains an explicit choice.
    """
    major, minor, patch = parse_version(base)
    bump = _bump_for(_as_commits(commits))
    if bump is None:
        return format_version((major, minor, patch))
    if major == 0:
        if bump == "major":
            bump = "minor"
        elif bump == "minor":
            bump = "patch"
    if bump == "major":
        return format_version((major + 1, 0, 0))
    if bump == "minor":
        return format_version((major, minor + 1, 0))
    return format_version((major, minor, patch + 1))


def _entry_line(commit: ParsedCommit) -> list[str]:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    lines = [f"- {text}"]
    if commit.breaking_notes:
        for note in commit.breaking_notes:
            first, *rest = note.split("\n")
            lines.append(f"  - BREAKING CHANGE: {first}")
            lines.extend(f"    {extra}" for extra in rest)
    return lines


def _section_key(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(version: str, commits: Iterable[object], date: Optional[str] = None) -> str:
    """Render Markdown release notes for ``version``.

    ``date`` is written verbatim when given (e.g. ``2026-01-02``); nothing
    reads the clock.  Empty sections are omitted.
    """
    parse_version(version)
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_commits(commits):
        groups[_section_key(commit)].extend(_entry_line(commit))

    heading = f"## [{version.lstrip('v')}]"
    if date:
        heading += f" - {date}"
    out: list[str] = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(groups[key])
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def build_release(
    base: str, commits: Iterable[object], date: Optional[str] = None
) -> Release:
    """Compute the next version and its release notes in one call."""
    messages = list(commits)
    parsed = _as_commits(messages)
    version = next_version(base, parsed)
    return Release(
        version=version,
        previous_version=format_version(parse_version(base)),
        bump=_bump_for(parsed),
        notes=render_release_notes(version, parsed, date=date),
    )
