"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  Three entry points:

- :func:`parse_commit` turns one commit message into a :class:`Commit`.
  Messages whose header is not ``type(scope)!: subject`` are kept as
  non-conventional commits so nothing is silently dropped.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a list of commit messages.
- :func:`render_release_notes` renders grouped Markdown release notes.

Bump rules: a breaking change bumps major, a ``feat`` bumps minor and a
``fix`` bumps patch.  Before 1.0.0 everything shifts down one level: a
breaking change bumps minor and ``feat``/``fix`` bump patch.  Other commits
do not bump, so the base version is returned unchanged.

Release notes list sections in :data:`SECTIONS` order, skip empty sections
and keep commits in input order, so identical inputs always render the same.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "Commit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-note section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #|BREAKING[ -]CHANGE: )")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the raw first line.  ``breaking_note`` holds the text of a
    ``BREAKING CHANGE:`` footer, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> Commit:
    """Parse a Conventional Commit ``message``; raise :class:`TypeError` on non-strings."""
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return Commit("", None, header, False, None, False)
    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_note(body: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if _FOOTER_TOKEN.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base: str, commits: Sequence[str]) -> str:
    """Return the version following ``base`` (``MAJOR.MINOR.PATCH``) for ``commits``.

    Raise :class:`ValueError` when ``base`` is not a plain SemVer core version.
    """
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    level = max((_bump_level(parse_commit(message)) for message in commits), default=0)
    if major == 0 and level > _PATCH:
        level -= 1
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: Commit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _bullet(commit: Commit) -> str:
    label = commit.scope
    if commit.conventional and _section(commit) == OTHER_SECTION:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    text = f"**{label}:** {commit.subject}" if label else commit.subject
    if commit.breaking_note:
        text = f"{text} ({commit.breaking_note})"
    return f"- {text}"


def render_release_notes(version: str, commits: Sequence[str]) -> str:
    """Render Markdown release notes for ``version`` grouped by :data:`SECTIONS`."""
    grouped: dict[str, list[str]] = {section: [] for section in SECTIONS}
    for message in commits:
        commit = parse_commit(message)
        if commit.subject:
            grouped[_section(commit)].append(_bullet(commit))
    lines = [f"## {version}"]
    for section in SECTIONS:
        if grouped[section]:
            lines += ["", f"### {section}", "", *grouped[section]]
    return "\n".join(lines) + "\n"
