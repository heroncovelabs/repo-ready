"""Conventional Commits parsing and deterministic SemVer changelog builder.

- :func:`parse_commit` parses one commit message into a :class:`ParsedCommit`
  (``type``, optional ``scope``, ``breaking`` flag, ``description``, ``body``
  and ``footers``). Messages that do not follow the Conventional Commits
  subject form return ``None``.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` version and a commit list. Breaking changes bump the
  major version; ``feat`` bumps the minor version; anything else that is a
  Conventional Commit bumps the patch version. Pre-1.0 versions (``0.x``)
  follow the usual convention: breaking changes bump the minor version and
  features bump the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_SUBJECT_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": ?(?P<description>.*)$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z-]*):[ \t]?(?P<value>.*)$")
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTION_ORDER = ("breaking", "feat", "fix", "other")
_SECTION_TITLES = {
    "breaking": "BREAKING CHANGES",
    "feat": "Features",
    "fix": "Bug Fixes",
    "other": "Other Changes",
}


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def breaking_description(self) -> str | None:
        """The text of the first ``BREAKING CHANGE`` footer, if any."""
        for token, value in self.footers:
            if _BREAKING_FOOTER_RE.match(f"{token}:"):
                return value
        return None


def parse_commit(message: str) -> ParsedCommit | None:
    """Parse a commit ``message`` following the Conventional Commits spec.

    Returns ``None`` when the subject line is not ``type(scope)!: description``
    (scope and ``!`` optional, description non-empty). A ``BREAKING CHANGE``
    or ``BREAKING-CHANGE`` footer, or a ``!`` before the colon, marks the
    commit as breaking.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    if not message.strip():
        raise ValueError("message must not be empty")

    lines = message.replace("\r\n", "\n").split("\n")
    subject = lines[0].strip()
    match = _SUBJECT_RE.match(subject)
    if match is None:
        return None
    description = match.group("description").strip()
    if not description:
        return None
    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip()
        if not scope:
            return None

    rest = lines[1:]
    while rest and not rest[0].strip():
        rest.pop(0)

    footers: list[tuple[str, str]] = []
    body_lines: list[str] = list(rest)
    # Footers are the trailing paragraph(s) that start with a footer token.
    while body_lines:
        last = body_lines[-1].strip()
        if not last:
            body_lines.pop()
            continue
        footer = _FOOTER_RE.match(last)
        if footer is None:
            break
        footers.insert(0, (footer.group("token"), footer.group("value").strip()))
        body_lines.pop()
    body = "\n".join(body_lines).strip()

    breaking = bool(match.group("breaking")) or any(
        _BREAKING_FOOTER_RE.match(f"{token}:") for token, _ in footers
    )
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope or None,
        description=description,
        breaking=breaking,
        body=body,
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``) into integers.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for anything that is not a plain three-part numeric version without
    leading zeros.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _as_commit(item: ParsedCommit | str) -> ParsedCommit | None:
    if isinstance(item, ParsedCommit):
        return item
    if isinstance(item, str):
        return parse_commit(item)
    raise TypeError("commits must contain ParsedCommit or str items")


def _bump_level(commit: ParsedCommit, pre_1_0: bool) -> int:
    """Return 0 (none), 1 (patch), 2 (minor) or 3 (major) for ``commit``."""
    if commit.breaking:
        return 2 if pre_1_0 else 3
    if commit.type == "feat":
        return 1 if pre_1_0 else 2
    return 1


def next_version(
    base_version: str, commits: Iterable[ParsedCommit | str]
) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``commits`` may hold :class:`ParsedCommit` objects or raw commit messages.
    Non-conventional messages are ignored. The largest bump wins:

    - breaking change: major bump (minor bump while ``major == 0``);
    - ``feat``: minor bump (patch bump while ``major == 0``);
    - any other conventional commit: patch bump.

    When no commit requires a bump the base version is returned unchanged.
    Raises :class:`ValueError` for an invalid base version and
    :class:`TypeError` for an unsupported commit item.
    """
    major, minor, patch = parse_version(base_version)
    pre_1_0 = major == 0
    level = 0
    for item in commits:
        commit = _as_commit(item)
        if commit is None:
            continue
        level = max(level, _bump_level(commit, pre_1_0))

    if level == 3:
        return f"{major + 1}.0.0"
    if level == 2:
        if pre_1_0:
            return f"0.{minor + 1}.0"
        return f"{major}.{minor + 1}.0"
    if level == 1:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_key(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def _format_item(commit: ParsedCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.description}"
    return f"- {commit.description}"


def render_release_notes(
    commits: Iterable[ParsedCommit | str], version: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``commits``.

    The heading is ``## [version]`` (or ``## Unreleased`` when ``version`` is
    ``None``). Sections appear in the order breaking changes, features, fixes,
    other changes; empty sections are omitted. Items keep their input order.
    Non-conventional messages are skipped. The output ends with a newline.
    """
    if version is None:
        heading = "## Unreleased"
    else:
        if not isinstance(version, str):
            raise TypeError("version must be a str or None")
        if not version.strip():
            raise ValueError("version must not be empty")
        heading = f"## [{version.strip()}]"

    groups: dict[str, list[str]] = {key: [] for key in _SECTION_ORDER}
    for item in commits:
        commit = _as_commit(item)
        if commit is None:
            continue
        groups[_section_key(commit)].append(_format_item(commit))

    lines = [heading, ""]
    if not any(groups.values()):
        lines.append("_No notable changes._")
        lines.append("")
    for key in _SECTION_ORDER:
        if not groups[key]:
            continue
        lines.append(f"### {_SECTION_TITLES[key]}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
