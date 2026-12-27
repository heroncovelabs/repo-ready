"""Conventional Commits parsing, SemVer next-version and release-note rendering.

``parse_commit`` splits one commit message into its Conventional Commits parts
(type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer and
subject).  Messages that do not follow the convention are still accepted: they
are returned with ``conventional=False`` and fall into the "other" group.

``next_version`` computes the next semantic version from a base ``MAJOR.MINOR.PATCH``
version and a list of commit messages:

- a breaking change bumps MAJOR once the project is at ``1.0.0`` or later;
- a breaking change in a ``0.x`` project bumps MINOR instead (pre-1.0 rule);
- ``feat`` bumps MINOR (and PATCH in ``0.x``);
- ``fix`` and ``perf`` bump PATCH;
- every other type, and non-conventional messages, do not bump.

``build_release_notes`` renders deterministic Markdown grouped into
"Breaking Changes", "Features", "Fixes" and "Other Changes", in that order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "next_version",
    "build_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_GROUP_TITLES = (
    ("breaking", "Breaking Changes"),
    ("feature", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type``, ``scope`` and ``breaking_note`` are ``None`` when absent.
    ``type`` is lower-cased.  For non-conventional messages ``subject`` is the
    first line of the message and ``breaking`` is always ``False``.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    body: str

    @property
    def category(self) -> str:
        """Return ``breaking``, ``feature``, ``fix`` or ``other``."""
        if self.breaking:
            return "breaking"
        if self.type == "feat":
            return "feature"
        if self.type in ("fix", "perf"):
            return "fix"
        return "other"


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    text = message.strip()
    if not text:
        raise ValueError("commit message must not be empty")
    lines = [line.rstrip() for line in text.splitlines()]
    header = lines[0]
    rest = lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_note=None,
            body=body,
        )

    breaking_note: str | None = None
    for line in rest:
        footer = _BREAKING_FOOTER_RE.match(line.strip())
        if footer is not None:
            breaking_note = footer.group("text").strip()
            break
    breaking = bool(match.group("bang")) or breaking_note is not None
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_note=breaking_note,
        body=body,
    )


def _parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(
            f"invalid base version {version!r} (expected MAJOR.MINOR.PATCH)"
        )
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _parse_messages(commits: Iterable[str]) -> list[ParsedCommit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of str, not a str")
    parsed: list[ParsedCommit] = []
    for message in commits:
        parsed.append(parse_commit(message))
    return parsed


def next_version(base: str, commits: Iterable[str]) -> str | None:
    """Return the next SemVer version after ``base`` for ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (optional leading ``v``).  Returns
    ``None`` when no commit calls for a release.

    Raises :class:`TypeError` / :class:`ValueError` for malformed input.
    """
    major, minor, patch = _parse_version(base)
    parsed = _parse_messages(commits)

    level = 0  # 0 none, 1 patch, 2 minor, 3 major
    for commit in parsed:
        category = commit.category
        if category == "breaking":
            needed = 2 if major == 0 else 3
        elif category == "feature":
            needed = 1 if major == 0 else 2
        elif category == "fix":
            needed = 1
        else:
            needed = 0
        level = max(level, needed)

    if level == 0:
        return None
    if level == 3:
        return f"{major + 1}.0.0"
    if level == 2:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def build_release_notes(commits: Iterable[str], version: str | None = None) -> str:
    """Render deterministic Markdown release notes for ``commits``.

    The heading is ``## [X.Y.Z]`` when ``version`` is given (validated as
    ``MAJOR.MINOR.PATCH``) and ``## [Unreleased]`` otherwise.  Groups appear in
    the order breaking changes, features, fixes, other changes; empty groups are
    omitted and entries inside a group are sorted by scope then subject.

    Raises :class:`TypeError` / :class:`ValueError` for malformed input.
    """
    if version is None:
        title = "Unreleased"
    else:
        title = ".".join(str(part) for part in _parse_version(version))
    parsed = _parse_messages(commits)

    lines = [f"## [{title}]", ""]
    if not parsed:
        lines.extend(["_No notable changes._", ""])
    for category, heading in _GROUP_TITLES:
        group = sorted(
            (c for c in parsed if c.category == category),
            key=lambda c: (c.scope or "", c.subject, c.raw),
        )
        if not group:
            continue
        lines.extend([f"### {heading}", ""])
        for commit in group:
            entry = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
            lines.append(f"- {entry}")
            if commit.breaking and commit.breaking_note:
                lines.append(f"  - BREAKING CHANGE: {commit.breaking_note}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
