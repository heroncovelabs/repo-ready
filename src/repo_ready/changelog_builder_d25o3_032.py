"""Conventional Commits parser and SemVer changelog / next-version builder.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a base version and a
list of messages, ``render_release_notes`` renders grouped Markdown notes, and
``build_release`` does both at once.

Version bumps: from ``1.0.0`` on, a breaking change bumps major, a ``feat``
bumps minor and any other commit bumps patch.  Before ``1.0.0`` (major ``0``)
breaking changes and features both bump minor and everything else bumps patch,
so ``1.0.0`` is never reached automatically.  Pure standard library.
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

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# Start of any git-trailer style footer; ends the value of the previous one.
_FOOTER_RE = re.compile(r"(?:BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_BREAKING_RE = re.compile(r"BREAKING[ -]CHANGE:[ \t]+(?P<value>\S.*)")
_IDENTIFIER = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    rf"(?:-{_IDENTIFIER}(?:\.{_IDENTIFIER})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

_SECTIONS = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking_changes`` holds the text of each
    ``BREAKING CHANGE`` footer, collapsed to one line.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_changes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Release:
    """The next version and the Markdown release notes for it."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message``.

    A commit is breaking when its header has ``!`` or it has a
    ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer.  Footers must be
    separated from the header by a blank line.  Non-conventional messages are
    kept (``type`` is ``None``) and their breaking footers are still honoured.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")
    header = lines[0].strip()
    footers = _breaking_footers(lines[1:])
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return Commit(None, header, breaking=bool(footers), breaking_changes=footers)
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=match.group("bang") is not None or bool(footers),
        breaking_changes=footers,
    )


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version following ``base_version``.

    See the module docstring for the bump rules.  With no messages the base
    version is kept.  A leading ``v``, pre-release and build metadata are
    accepted but dropped from the result.

    Raises ``ValueError`` for an invalid version or a blank message, and
    ``TypeError`` for a non-string message or a bare string as ``messages``.
    """
    return _bump(_parse_version(base_version), _parse_all(messages))


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes headed by ``version``.

    Sections appear as Breaking Changes, Features, Fixes, Other Changes, with
    empty ones omitted.  Each commit is listed once and keeps its input order
    within its section.

    Raises ``ValueError`` for a blank or multi-line version or a blank message,
    and ``TypeError`` for a non-string message or a bare string as ``messages``.
    """
    if not isinstance(version, str) or len(version.strip().splitlines()) != 1:
        raise ValueError(f"version must be a non-empty single line: {version!r}")
    return _render(version.strip(), _parse_all(messages))


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Compute the next version and render its release notes.

    ``messages`` is consumed once, so a generator is fine.  Errors are those of
    :func:`next_version`.
    """
    base = _parse_version(base_version)
    commits = _parse_all(messages)
    version = _bump(base, commits)
    return Release(version, _render(version, commits))


def _breaking_footers(lines: list[str]) -> tuple[str, ...]:
    values: list[list[str]] = []
    in_footers = False
    collecting = False
    after_blank = False
    for raw in lines:
        line = raw.rstrip()
        starts_footer = _FOOTER_RE.match(line) is not None
        if starts_footer and (after_blank or in_footers):
            in_footers = True
            match = _BREAKING_RE.fullmatch(line)
            collecting = match is not None
            if match is not None:
                values.append([match.group("value")])
        elif collecting:
            values[-1].append(line)
        after_blank = not line
    return tuple(" ".join(" ".join(parts).split()) for parts in values)


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.fullmatch(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _parse_all(messages: Iterable[str]) -> list[Commit]:
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of strings, not a single str")
    return [parse_commit(message) for message in messages]


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def _bump(base: tuple[int, int, int], commits: list[Commit]) -> str:
    major, minor, patch = base
    sections = {_section(commit) for commit in commits}
    if "Breaking Changes" in sections and major > 0:
        return f"{major + 1}.0.0"
    if "Breaking Changes" in sections or "Features" in sections:
        return f"{major}.{minor + 1}.0"
    if sections:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _render(version: str, commits: list[Commit]) -> str:
    lines = [f"## {version}", ""]
    if not commits:
        lines.append("_No notable changes._")
    for title in _SECTIONS:
        selected = [commit for commit in commits if _section(commit) == title]
        if not selected:
            continue
        lines += [f"### {title}", ""]
        for commit in selected:
            prefix = f"**{commit.scope}:** " if commit.scope else ""
            lines.append(f"- {prefix}{commit.subject}")
            lines += [f"  - {change}" for change in commit.breaking_changes]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
