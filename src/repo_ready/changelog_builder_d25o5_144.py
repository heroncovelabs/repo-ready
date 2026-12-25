"""Build SemVer release notes and next versions from Conventional Commits.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`, or ``None`` when the header does not follow the
``type(scope)!: subject`` grammar.  A commit is breaking when its header carries
``!`` or a footer starts with ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``).

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version (an optional
leading ``v`` is accepted) by the strongest change in the commit list:

- ``>=1.0.0``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch.
- ``0.y.z``: every bump shifts down one level, so breaking -> minor and
  ``feat``/``fix`` -> patch; a release never leaves 0.x on its own.

Any other commit (including non-conventional ones) leaves the version as is.

:func:`render_release_notes` groups commits into ``Breaking Changes``,
``Features``, ``Bug Fixes`` and ``Other Changes`` (in that order, empty
sections omitted).  Within a section entries are sorted by scope and text, so
the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "ConventionalCommit",
    "Release",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_BUMP_RANK = {PATCH: 1, MINOR: 2, MAJOR: 3}
_PRE_1_0_BUMP = {MAJOR: MINOR, MINOR: PATCH, PATCH: PATCH}

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER = re.compile(r"^(?P<token>BREAKING CHANGE|[A-Za-z][\w-]*)(?:: | #)(?P<value>.*)$")
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit header plus its breaking-change status."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None = None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` when it is not a Conventional Commit."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    if not lines:
        return None
    match = _HEADER.match(lines[0].strip())
    if match is None:
        return None
    note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match["type"].lower(),
        scope=match["scope"].strip() if match["scope"] else None,
        subject=match["subject"].strip(),
        breaking=bool(match["bang"]) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(lines: Sequence[str]) -> str | None:
    """Return the text of the first breaking-change footer, if any."""
    note: list[str] | None = None
    for line in lines:
        footer = _FOOTER.match(line)
        if note is None:
            if footer and footer["token"] in _BREAKING_TOKENS:
                note = [footer["value"].strip()]
        elif footer or not line.strip():
            break
        else:
            note.append(line.strip())
    return " ".join(part for part in note if part) if note is not None else None


def determine_bump(messages: Sequence[str]) -> str | None:
    """Return the strongest bump (ignoring 0.x rules) implied by ``messages``."""
    best: str | None = None
    for commit in _parse_all(messages):
        if commit is None:
            continue
        if commit.breaking:
            bump = MAJOR
        elif commit.type == "feat":
            bump = MINOR
        elif commit.type == "fix":
            bump = PATCH
        else:
            continue
        if best is None or _BUMP_RANK[bump] > _BUMP_RANK[best]:
            best = bump
    return best


def next_version(base_version: str, messages: Sequence[str]) -> str:
    """Return the version that follows ``base_version`` after ``messages``."""
    return _next(base_version, _effective_bump(base_version, messages))


def _effective_bump(base_version: str, messages: Sequence[str]) -> str | None:
    major, _, _ = _parse_version(base_version)
    bump = determine_bump(messages)
    if bump is not None and major == 0:
        bump = _PRE_1_0_BUMP[bump]
    return bump


def _next(base_version: str, bump: str | None) -> str:
    major, minor, patch = _parse_version(base_version)
    if bump == MAJOR:
        return f"{major + 1}.0.0"
    if bump == MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def render_release_notes(version: str, messages: Sequence[str]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    sections: dict[str, list[tuple[str, str]]] = {name: [] for name in _SECTIONS}
    for message, commit in zip(messages, _parse_all(messages)):
        if commit is None:
            if message.strip():
                sections["Other Changes"].append(("", message.strip().splitlines()[0].strip()))
            continue
        if commit.breaking:
            section, text = "Breaking Changes", commit.breaking_note or commit.subject
        elif commit.type == "feat":
            section, text = "Features", commit.subject
        elif commit.type == "fix":
            section, text = "Bug Fixes", commit.subject
        else:
            section, text = "Other Changes", commit.subject
        sections[section].append((commit.scope or "", text))

    out = [f"## {version}"]
    for name in _SECTIONS:
        entries = sorted(sections[name])
        if not entries:
            continue
        out += ["", f"### {name}", ""]
        out += [f"- **{scope}:** {text}" if scope else f"- {text}" for scope, text in entries]
    return "\n".join(out) + "\n"


def build_release(base_version: str, messages: Sequence[str]) -> Release:
    """Compute the next version and its release notes in one step."""
    bump = _effective_bump(base_version, messages)
    version = _next(base_version, bump)
    return Release(version=version, bump=bump, notes=render_release_notes(version, messages))


def _parse_all(messages: Sequence[str]) -> list[ConventionalCommit | None]:
    if not isinstance(messages, (list, tuple)):
        raise TypeError("messages must be a list or tuple of strings")
    return [parse_commit(message) for message in messages]
