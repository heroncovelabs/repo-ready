"""Conventional Commits parser and deterministic SemVer release builder.

- :func:`parse_commit` parses one commit message (``type(scope)!: subject``
  header, optional body and footers, ``BREAKING CHANGE`` footers).  Messages
  that do not follow the Conventional Commits header grammar yield ``None``.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` version and a list of commit messages.  While the
  major version is ``0`` (pre-1.0) a breaking change bumps the minor version
  and a ``feat`` bumps the patch version; ``fix``/``perf`` always bump patch.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.  Empty
  groups are omitted.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)"
    r"(?::[ \t]|[ \t]#)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_BASE_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_BUMP_PATCH = 1
_BUMP_MINOR = 2
_BUMP_MAJOR = 3

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (
    _SECTION_BREAKING,
    _SECTION_FEATURES,
    _SECTION_FIXES,
    _SECTION_OTHER,
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit.

    ``type`` is lower-cased; ``scope`` is ``None`` when the header has no
    scope; ``breaking`` is true for a ``!`` header marker or a
    ``BREAKING CHANGE`` footer; ``breaking_notes`` holds the values of the
    breaking footers; ``footers`` holds ``(token, value)`` pairs in order.
    """

    type: str
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_notes: tuple[str, ...]
    footers: tuple[tuple[str, str], ...]


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse one commit ``message``.

    Returns a :class:`ConventionalCommit`, or ``None`` when the header is not
    a Conventional Commit header.  Raises :class:`TypeError` for non-string
    input and :class:`ValueError` for an empty or blank message.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")

    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header = _HEADER_RE.match(lines[0].rstrip())
    if header is None:
        return None
    scope = header.group("scope")
    if scope is not None:
        scope = scope.strip()
        if not scope:
            return None

    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines[1:]:
        if not line.strip():
            if current:
                paragraphs.append(current)
                current = []
        else:
            current.append(line.rstrip())
    if current:
        paragraphs.append(current)

    body_paragraphs: list[str] = []
    footer_lines: list[str] = []
    in_footers = False
    for paragraph in paragraphs:
        if in_footers or _FOOTER_RE.match(paragraph[0]):
            in_footers = True
            footer_lines.extend(paragraph)
        else:
            body_paragraphs.append("\n".join(paragraph))

    footers: list[list[str]] = []
    for line in footer_lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            footers.append([footer.group("token"), footer.group("value").strip()])
        else:
            footers[-1][1] = f"{footers[-1][1]}\n{line.strip()}"

    breaking_notes = tuple(
        value for token, value in footers if token in _BREAKING_TOKENS
    )
    breaking = bool(header.group("bang")) or bool(breaking_notes)

    return ConventionalCommit(
        type=header.group("type").lower(),
        scope=scope,
        subject=header.group("subject").strip(),
        body="\n\n".join(body_paragraphs),
        breaking=breaking,
        breaking_notes=breaking_notes,
        footers=tuple((token, value) for token, value in footers),
    )


def _parse_base(base: str) -> tuple[int, int, int]:
    if not isinstance(base, str):
        raise TypeError("base version must be a str")
    match = _BASE_RE.match(base.strip())
    if match is None:
        raise ValueError(
            f"invalid base version {base!r} (expected MAJOR.MINOR.PATCH)"
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _bump_level(commit: ConventionalCommit) -> int:
    if commit.breaking:
        return _BUMP_MAJOR
    if commit.type == "feat":
        return _BUMP_MINOR
    if commit.type in ("fix", "perf"):
        return _BUMP_PATCH
    return 0


def next_version(base: str, commits: Iterable[str]) -> str | None:
    """Return the next SemVer version after ``base`` for ``commits``.

    ``base`` is ``MAJOR.MINOR.PATCH`` (an optional leading ``v`` is allowed).
    Each commit message is parsed; non-conventional messages are ignored.

    Bump rules (the highest applicable one wins):

    - a breaking change bumps MAJOR, or MINOR while the major version is 0;
    - ``feat`` bumps MINOR, or PATCH while the major version is 0;
    - ``fix`` and ``perf`` bump PATCH.

    Returns ``None`` when no commit warrants a release.  Raises
    :class:`TypeError` for a non-string base or a non-string commit, and
    :class:`ValueError` for a malformed base version or a blank commit.
    """
    major, minor, patch = _parse_base(base)
    level = 0
    for message in commits:
        if not isinstance(message, str):
            raise TypeError("commit messages must be str")
        if not message.strip():
            raise ValueError("commit messages must not be blank")
        commit = parse_commit(message)
        if commit is None:
            continue
        if major == 0 and commit.breaking:
            commit_level = _BUMP_MINOR
        elif major == 0 and commit.type == "feat" and not commit.breaking:
            commit_level = _BUMP_PATCH
        else:
            commit_level = _bump_level(commit)
        level = max(level, commit_level)

    if level == 0:
        return None
    if level == _BUMP_MAJOR:
        return f"{major + 1}.0.0"
    if level == _BUMP_MINOR:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _section_for(message: str) -> tuple[str, str]:
    """Return ``(section, entry_text)`` for one commit message."""
    commit = parse_commit(message)
    if commit is None:
        first = message.strip().splitlines()[0].strip()
        return _SECTION_OTHER, f"- {first}"
    entry = commit.subject
    if commit.scope:
        entry = f"**{commit.scope}:** {entry}"
    if commit.breaking:
        section = _SECTION_BREAKING
    elif commit.type == "feat":
        section = _SECTION_FEATURES
    elif commit.type in ("fix", "perf"):
        section = _SECTION_FIXES
    else:
        section = _SECTION_OTHER
    return section, f"- {entry}"


def render_release_notes(
    version: str, commits: Iterable[str], date: str | None = None
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    The heading is ``## [X.Y.Z] - DATE`` (``## [X.Y.Z]`` when ``date`` is
    ``None``).  Sections appear in the fixed order Breaking Changes, Features,
    Fixes, Other Changes; empty sections are omitted and entries keep the
    order of ``commits``.  A breaking commit is listed only under Breaking
    Changes.  Non-conventional commits are listed under Other Changes using
    their first line.  Output ends with a single newline.

    Raises :class:`TypeError` for non-string arguments, :class:`ValueError`
    for a malformed version, an invalid ISO date or a blank commit.
    """
    major, minor, patch = _parse_base(version)
    normalized = f"{major}.{minor}.{patch}"
    if date is not None:
        if not isinstance(date, str):
            raise TypeError("date must be a str or None")
        if not _DATE_RE.match(date):
            raise ValueError(f"invalid date {date!r} (expected YYYY-MM-DD)")
        try:
            _datetime.date.fromisoformat(date)
        except ValueError as exc:
            raise ValueError(f"invalid date {date!r} (expected YYYY-MM-DD)") from exc

    groups: dict[str, list[str]] = {name: [] for name in _SECTION_ORDER}
    for message in commits:
        if not isinstance(message, str):
            raise TypeError("commit messages must be str")
        if not message.strip():
            raise ValueError("commit messages must not be blank")
        section, entry = _section_for(message)
        groups[section].append(entry)

    heading = f"## [{normalized}]" if date is None else f"## [{normalized}] - {date}"
    lines = [heading, ""]
    if not any(groups.values()):
        lines.extend(["_No notable changes._", ""])
    for name in _SECTION_ORDER:
        if groups[name]:
            lines.extend([f"### {name}", ""])
            lines.extend(groups[name])
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
