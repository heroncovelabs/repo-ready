"""Conventional Commits parsing and deterministic SemVer release building.

- :func:`parse_commit` splits a commit message into type, optional scope,
  the ``!`` breaking marker, the subject, the body and footers, and detects
  ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers.  Messages that do not
  follow the convention are returned with ``is_conventional=False`` instead
  of raising.
- :func:`determine_bump` and :func:`next_version` compute the next SemVer
  version from a base version and a commit list.  Pre-1.0 (``0.x``) versions
  follow the usual convention: a breaking change bumps the minor version and
  features/fixes bump the patch version.  At ``1.0.0`` and above, breaking
  changes bump the major version and features bump the minor version.
- :func:`render_release_notes` renders Markdown grouped as Breaking Changes,
  Features, Fixes and Other Changes, in that order.  Within a group, commits
  keep the order in which they were supplied, so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "ReleaseBuild",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]+|[ \t]+#)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_GROUP_BREAKING = "Breaking Changes"
_GROUP_FEATURES = "Features"
_GROUP_FIXES = "Fixes"
_GROUP_OTHER = "Other Changes"
_GROUP_ORDER = (_GROUP_BREAKING, _GROUP_FEATURES, _GROUP_FIXES, _GROUP_OTHER)

_BUMP_ORDER = {None: 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` is ``None``, ``subject`` is the
    first line of the message, and ``breaking`` is ``False``.
    """

    raw: str
    is_conventional: bool
    type: str | None = None
    scope: str | None = None
    subject: str = ""
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ReleaseBuild:
    """Result of :func:`build_release`."""

    base_version: str
    bump: str | None
    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.

    Raises :class:`ValueError` if the message is empty or only whitespace.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message is empty")

    lines = text.split("\n")
    header = lines[0].rstrip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            raw=message,
            is_conventional=False,
            subject=header.strip(),
        )

    # Body and footers are the paragraphs after the header.  The final
    # paragraph is a footer block when its first line looks like a footer.
    rest = lines[1:]
    while rest and not rest[0].strip():
        rest = rest[1:]
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in rest:
        if line.strip():
            current.append(line)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)

    footers: list[tuple[str, str]] = []
    if paragraphs and _FOOTER_RE.match(paragraphs[-1][0]):
        footer_lines = paragraphs.pop()
        for line in footer_lines:
            footer_match = _FOOTER_RE.match(line)
            if footer_match:
                footers.append(
                    (footer_match.group("token"), footer_match.group("value").strip())
                )
            elif footers:
                # Continuation of the previous footer value.
                token, value = footers[-1]
                footers[-1] = (token, f"{value}\n{line.strip()}")
    body = "\n\n".join("\n".join(p) for p in paragraphs)

    breaking_values = [
        value for token, value in footers if token in _BREAKING_TOKENS
    ]
    breaking_footer = bool(breaking_values)
    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    return ConventionalCommit(
        raw=message,
        is_conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("breaking")) or breaking_footer,
        breaking_description=_one_line(breaking_values[0]) if breaking_values else None,
        body=body,
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed)."""
    match = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _commit_bump(commit: ConventionalCommit) -> str | None:
    """Return the bump level a single commit asks for, ignoring 0.x rules."""
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type == "fix":
        return "patch"
    return None


def determine_bump(
    base_version: str, commits: Iterable[ConventionalCommit | str]
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None``.

    ``None`` means no commit calls for a release.  On a ``0.x`` base version a
    breaking change is reported as ``"minor"`` and features/fixes as
    ``"patch"``; the major component is never bumped from 0 by this function.
    """
    major = parse_version(base_version)[0]
    highest: str | None = None
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        level = _commit_bump(commit)
        if _BUMP_ORDER[level] > _BUMP_ORDER[highest]:
            highest = level
    if highest == "major" and major == 0:
        return "minor"
    if highest == "minor" and major == 0:
        return "patch"
    return highest


def next_version(
    base_version: str, commits: Iterable[ConventionalCommit | str]
) -> str:
    """Return the next version. Unchanged when no commit requires a release."""
    major, minor, patch = parse_version(base_version)
    bump = determine_bump(base_version, list(commits))
    if bump is None:
        return f"{major}.{minor}.{patch}"
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _group_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return _GROUP_BREAKING
    if commit.type == "feat":
        return _GROUP_FEATURES
    if commit.type == "fix":
        return _GROUP_FIXES
    return _GROUP_OTHER


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _entry_for(commit: ConventionalCommit) -> str:
    if not commit.is_conventional:
        return f"- {commit.subject}"
    text = commit.subject
    if commit.breaking_description and commit.breaking_description != text:
        text = f"{text} (BREAKING CHANGE: {commit.breaking_description})"
    if commit.scope:
        return f"- **{commit.scope}**: {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[ConventionalCommit | str]
) -> str:
    """Render Markdown release notes for ``version``.

    Output starts with ``## <version>``, followed by one ``###`` section per
    non-empty group in the order Breaking Changes, Features, Fixes, Other
    Changes.  The result ends with a single newline.
    """
    parse_version(version)
    groups: dict[str, list[str]] = {name: [] for name in _GROUP_ORDER}
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        groups[_group_for(commit)].append(_entry_for(commit))

    display = version.strip()
    lines = [f"## {display}", ""]
    if not any(groups.values()):
        lines.append("_No changes._")
    for name in _GROUP_ORDER:
        if not groups[name]:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.extend(groups[name])
        lines.append("")
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"


def build_release(
    base_version: str, messages: Sequence[str]
) -> ReleaseBuild:
    """Compute the next version and release notes from raw commit messages."""
    commits = [parse_commit(message) for message in messages]
    bump = determine_bump(base_version, commits)
    version = next_version(base_version, commits)
    notes = render_release_notes(version, commits)
    return ReleaseBuild(
        base_version=base_version.strip(),
        bump=bump,
        version=version,
        notes=notes,
    )
