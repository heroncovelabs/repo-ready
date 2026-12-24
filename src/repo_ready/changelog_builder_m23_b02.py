"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` reads one full commit message (header, body and footers),
``next_version`` computes the next SemVer version from a base version,
``render_release_notes`` renders grouped Markdown and ``build_release`` does
both at once.

Version rules, using the strongest change in the commit list:

============================  ==========  =======
Change                        ``>=1.0.0``  ``0.x``
============================  ==========  =======
breaking (``!`` or footer)    major       minor
``feat``                      minor       minor
anything else                 patch       patch
============================  ==========  =======

A ``0.x`` version is never promoted to ``1.0.0`` automatically. Messages that
do not follow Conventional Commits are kept as other changes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# A footer is ``Token: value`` or ``Token #value``; only BREAKING CHANGE has a space.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]+|$)| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})

_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"v?(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-{_PRE_ID}(?:\.{_PRE_ID})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional commit, whose
    ``subject`` is then its whole first line. ``scope`` is ``None`` when absent
    or blank. ``breaking_notes`` holds the text of each breaking-change footer.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Release:
    """The next version and its Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message``.

    A commit is breaking when its header carries ``!`` or it has a
    ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer (upper case, in a footer
    block that follows a blank line).

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if it
    is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    notes, has_footer = _breaking_footers(lines[1:])
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header, breaking=has_footer, breaking_notes=notes)
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=has_footer or match.group("bang") is not None,
        breaking_notes=notes,
    )


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version that follows ``base_version``.

    A leading ``v``, pre-release and build metadata are accepted and dropped.
    With no commits the base version core is returned unchanged. Blank messages
    are not commits and are ignored.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` for a commit that is neither ``str`` nor :class:`Commit`.
    """
    major, minor, patch = _parse_version(base_version)
    parsed = _parse_all(commits)
    if not parsed:
        return f"{major}.{minor}.{patch}"
    breaking = any(commit.breaking for commit in parsed)
    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or any(commit.type == "feat" for commit in parsed):
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Sections are Breaking Changes, Features, Fixes and Other Changes, in that
    order, with empty sections omitted. Each commit appears once and keeps its
    input order within a section. The heading uses the version core.

    Raises the same errors as :func:`next_version`.
    """
    major, minor, patch = _parse_version(version)
    grouped: dict[str, list[Commit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _parse_all(commits):
        grouped[_group(commit)].append(commit)

    lines = [f"## {major}.{minor}.{patch}", ""]
    if not any(grouped.values()):
        lines.append("_No changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: Iterable[str | Commit]) -> Release:
    """Return the next version after ``base_version`` with its release notes.

    Raises the same errors as :func:`next_version`.
    """
    parsed = _parse_all(commits)
    version = next_version(base_version, parsed)
    return Release(version=version, notes=render_release_notes(version, parsed))


def _breaking_footers(lines: list[str]) -> tuple[tuple[str, ...], bool]:
    """Return breaking footer texts and whether any breaking footer exists."""
    values: list[list[str]] = []
    in_footers = False
    collecting = False
    after_blank = False
    for line in lines:
        match = _FOOTER_RE.match(line.rstrip())
        if match is not None and (in_footers or after_blank):
            in_footers = True
            collecting = match.group("token") in _BREAKING_TOKENS
            if collecting:
                values.append([match.group("value")])
        elif collecting:
            values[-1].append(line)
        after_blank = not line.strip()
    notes = tuple(" ".join(" ".join(value).split()) for value in values)
    return tuple(note for note in notes if note), bool(values)


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.fullmatch(version) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def _parse_all(commits: Iterable[str | Commit]) -> list[Commit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of messages, not a single str")
    parsed: list[Commit] = []
    for item in commits:
        if isinstance(item, Commit):
            parsed.append(item)
        elif not isinstance(item, str) or item.strip():
            parsed.append(parse_commit(item))
    return parsed


def _group(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def _render_commit(commit: Commit) -> list[str]:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return [f"- {prefix}{commit.subject}"] + [f"  - {note}" for note in commit.breaking_notes]
