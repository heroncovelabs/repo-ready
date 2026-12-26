"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits one commit message into its Conventional Commits
parts: ``type``, optional ``scope``, the breaking marker ``!``, the
``subject`` and any ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footers.
Messages that do not follow the convention are returned with
``conventional=False`` rather than raising, so they can still be listed.

``next_version`` computes the next SemVer version from a base version and a
list of commit messages.  Breaking changes bump the major component, ``feat``
bumps the minor component and ``fix``/``perf`` bump the patch component.  Pre-1.0
versions (``0.x``) follow the usual convention in which a breaking change bumps
the minor component and a feature bumps the patch component.  When no commit
requires a bump the base version is returned unchanged.

``render_release_notes`` renders grouped Markdown release notes.  Sections are
emitted in the fixed order: breaking changes, features, fixes, other changes.
Each commit appears in exactly one section: breaking commits go to the breaking
section, otherwise ``feat`` goes to features, ``fix``/``perf`` to fixes, and
everything else (including non-conventional messages) to other changes.
Within a section, entries keep their input order so the output is deterministic.

``build_changelog`` combines the two: it returns the next version together with
the rendered notes for the given commit list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "ParsedCommit",
    "Release",
    "parse_commit",
    "parse_version",
    "format_version",
    "next_version",
    "render_release_notes",
    "build_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]*| #)(?P<value>.*)$"
)
_BREAKING_TOKEN_RE = re.compile(r"^BREAKING[ -]CHANGE$")
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)

_SECTION_ORDER = ("breaking", "features", "fixes", "other")
_SECTION_TITLES = {
    "breaking": "BREAKING CHANGES",
    "features": "Features",
    "fixes": "Bug Fixes",
    "other": "Other Changes",
}
_FIX_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type``, ``scope``, ``subject`` and ``footers`` are only meaningful when
    ``conventional`` is true; otherwise ``type`` and ``scope`` are ``None``,
    ``subject`` is the first line of the message and ``footers`` is empty.
    ``breaking`` is true when the header carries ``!`` or a ``BREAKING CHANGE``
    footer is present.  ``breaking_description`` holds the text of the first
    breaking footer, or ``None``.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_changelog`."""

    version: str
    bump: str
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one Conventional Commit ``message``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    an empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    if not message.strip():
        raise ValueError("message must not be empty")

    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
        )

    footers, breaking_description = _parse_footers(lines[1:])
    has_bang = match.group("breaking") is not None
    scope = match.group("scope")
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope if scope else None,
        subject=match.group("subject"),
        breaking=has_bang or breaking_description is not None,
        breaking_description=breaking_description,
        footers=tuple(footers),
    )


def _parse_footers(lines: Sequence[str]) -> tuple[list[tuple[str, str]], str | None]:
    """Collect footers from the lines following the header.

    A footer starts with a token followed by ``: `` or `` #``.  Lines that do
    not start a footer continue the previous footer's value.  Blank lines
    before the first footer are ignored.
    """
    footers: list[tuple[str, str]] = []
    for line in lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            token = footer.group("token")
            value = footer.group("value").strip()
            if _BREAKING_TOKEN_RE.match(token):
                token = "BREAKING CHANGE"
            footers.append((token, value))
        elif footers and line.strip():
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
    breaking_description = next(
        (value for token, value in footers if token == "BREAKING CHANGE"), None
    )
    return footers, breaking_description


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for a plain ``MAJOR.MINOR.PATCH`` string.

    A leading ``v`` and pre-release/build suffixes are accepted and dropped.
    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    anything that is not a valid semantic version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    text = version[1:] if version.startswith("v") else version
    match = _SEMVER_RE.match(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def format_version(parts: tuple[int, int, int]) -> str:
    """Render ``(major, minor, patch)`` as ``MAJOR.MINOR.PATCH``."""
    major, minor, patch = parts
    return f"{major}.{minor}.{patch}"


def _bump_kind(commit: ParsedCommit, pre_one: bool) -> str | None:
    """Return the SemVer component a commit bumps, or ``None``.

    Pre-1.0 rules: a breaking change bumps ``minor`` and a feature bumps
    ``patch``.  From 1.0 onward breaking changes bump ``major`` and features
    bump ``minor``.  Fixes and perf changes always bump ``patch``.
    """
    if commit.breaking:
        return "minor" if pre_one else "major"
    if not commit.conventional or commit.type is None:
        return None
    if commit.type == "feat":
        return "patch" if pre_one else "minor"
    if commit.type in _FIX_TYPES:
        return "patch"
    return None


_RANK = {"patch": 1, "minor": 2, "major": 3}


def next_version(base_version: str, commit_messages: Iterable[str]) -> tuple[str, str]:
    """Compute the next version from ``base_version`` and commit messages.

    Returns ``(version, bump)`` where ``bump`` is ``"major"``, ``"minor"``,
    ``"patch"`` or ``"none"``.  When no commit requires a bump the base version
    is returned unchanged with ``"none"``.  Pre-1.0 base versions (``0.x.y``)
    use the 0.x rules described in the module docstring.

    Raises :class:`TypeError` for a non-string base version or a non-string
    commit message, and :class:`ValueError` for an invalid base version or an
    empty commit message.
    """
    major, minor, patch = parse_version(base_version)
    pre_one = major == 0
    strongest: str | None = None
    for message in _as_messages(commit_messages):
        kind = _bump_kind(parse_commit(message), pre_one)
        if kind is not None and (
            strongest is None or _RANK[kind] > _RANK[strongest]
        ):
            strongest = kind

    if strongest is None:
        return format_version((major, minor, patch)), "none"
    if strongest == "major":
        return format_version((major + 1, 0, 0)), "major"
    if strongest == "minor":
        if pre_one:
            return format_version((0, minor + 1, 0)), "minor"
        return format_version((major, minor + 1, 0)), "minor"
    return format_version((major, minor, patch + 1)), "patch"


def _as_messages(commit_messages: Iterable[str]) -> list[str]:
    if isinstance(commit_messages, str):
        raise TypeError("commit_messages must be an iterable of str, not str")
    messages = list(commit_messages)
    for message in messages:
        if not isinstance(message, str):
            raise TypeError("every commit message must be a str")
    return messages


def _section_key(commit: ParsedCommit) -> str | None:
    if commit.breaking:
        return "breaking"
    if not commit.conventional or commit.type is None:
        return "other"
    if commit.type == "feat":
        return "features"
    if commit.type in _FIX_TYPES:
        return "fixes"
    return "other"


def _entry_line(commit: ParsedCommit) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, commit_messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Output starts with ``## <version>`` and then one ``###`` section per
    non-empty group, in the order breaking changes, features, bug fixes, other
    changes.  Each commit appears once, in its group.  Empty input yields the
    heading followed by ``No notable changes.``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    an invalid version.
    """
    parse_version(version)
    commits = [parse_commit(m) for m in _as_messages(commit_messages)]
    groups: dict[str, list[str]] = {key: [] for key in _SECTION_ORDER}
    for commit in commits:
        groups[_section_key(commit)].append(_entry_line(commit))
        if commit.breaking and commit.breaking_description:
            groups["breaking"][-1] += f" ({commit.breaking_description})"

    lines = [f"## {version}", ""]
    if not any(groups.values()):
        lines.append("No notable changes.")
        return "\n".join(lines) + "\n"
    for key in _SECTION_ORDER:
        if groups[key]:
            lines.append(f"### {_SECTION_TITLES[key]}")
            lines.append("")
            lines.extend(groups[key])
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_changelog(
    base_version: str, commit_messages: Iterable[str]
) -> Release:
    """Compute the next version and its release notes in one call.

    Returns a :class:`Release` with ``version``, ``bump`` and ``notes``.
    Raises the same errors as :func:`next_version`.
    """
    messages = _as_messages(commit_messages)
    version, bump = next_version(base_version, messages)
    notes = render_release_notes(version, messages)
    return Release(version=version, bump=bump, notes=notes)
