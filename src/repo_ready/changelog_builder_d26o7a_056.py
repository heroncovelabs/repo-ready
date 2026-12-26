"""Conventional Commits parsing and deterministic SemVer release builder.

- :func:`parse_commit` splits a commit message into type, optional scope,
  breaking marker (``!`` after the type/scope or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer), and subject.  Messages that do not follow the
  Conventional Commits header shape are returned as non-conventional commits.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a commit list.  Pre-1.0 (``0.x``) versions follow the
  usual convention: breaking changes bump the minor component, features and
  fixes bump the patch component, and ``1.0.0`` is never reached implicitly.
  At 1.x and above, breaking changes bump major, features bump minor and fixes
  bump patch.  Other commits and non-conventional commits never trigger a bump.
- :func:`render_release_notes` renders grouped Markdown with sections ordered
  as: breaking changes, features, fixes, other changes.  Output depends only
  on its inputs (no clock access, stable ordering), so identical inputs always
  produce identical text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "SemVer",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_commits",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_TYPE_SECTIONS = {"feat": "features", "fix": "fixes"}
_SECTION_TITLES = (
    ("breaking", "Breaking Changes"),
    ("features", "Features"),
    ("fixes", "Fixes"),
    ("other", "Other Changes"),
)


class BumpLevel(IntEnum):
    """Ordered SemVer bump levels; higher values dominate."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class SemVer:
    """A plain ``MAJOR.MINOR.PATCH`` version."""

    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, text: str) -> SemVer:
        match = _SEMVER_RE.match(text.strip())
        if match is None:
            raise ValueError(f"not a MAJOR.MINOR.PATCH version: {text!r}")
        return cls(int(match["major"]), int(match["minor"]), int(match["patch"]))

    def bump(self, level: BumpLevel) -> SemVer:
        """Return the version bumped at ``level`` under 0.x or 1.x+ rules."""
        if level is BumpLevel.NONE:
            return self
        if self.major == 0:
            # Pre-1.0: breaking changes move the minor, everything else the patch.
            if level is BumpLevel.MAJOR:
                return SemVer(0, self.minor + 1, 0)
            return SemVer(0, self.minor, self.patch + 1)
        if level is BumpLevel.MAJOR:
            return SemVer(self.major + 1, 0, 0)
        if level is BumpLevel.MINOR:
            return SemVer(self.major, self.minor + 1, 0)
        return SemVer(self.major, self.minor, self.patch + 1)

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``subject`` is the first line of the message and ``breaking`` is false.
    """

    raw: str
    type: str | None
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_description: str | None
    conventional: bool

    @property
    def section(self) -> str:
        """Release-note section key: ``breaking``, ``features``, ``fixes`` or ``other``."""
        if self.breaking:
            return "breaking"
        if self.type is None:
            return "other"
        return _TYPE_SECTIONS.get(self.type, "other")


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message (subject line, optional body and footers)."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    first, _, rest = text.partition("\n")
    first = first.strip()
    body = rest.strip("\n")

    footer_description: str | None = None
    for line in body.split("\n"):
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            footer_description = footer["text"].strip()
            break

    header = _HEADER_RE.match(first)
    if header is None or not header["subject"].strip():
        return ConventionalCommit(
            raw=message,
            type=None,
            scope=None,
            subject=first,
            body=body,
            breaking=False,
            breaking_description=None,
            conventional=False,
        )

    breaking = bool(header["bang"]) or footer_description is not None
    description: str | None = None
    if breaking:
        description = footer_description or header["subject"].strip()
    scope = header["scope"]
    if scope is not None:
        scope = scope.strip() or None
    return ConventionalCommit(
        raw=message,
        type=header["type"].lower(),
        scope=scope,
        subject=header["subject"].strip(),
        body=body,
        breaking=breaking,
        breaking_description=description,
        conventional=True,
    )


def parse_commits(messages: Iterable[str]) -> list[ConventionalCommit]:
    """Parse several commit messages, preserving input order."""
    return [parse_commit(message) for message in messages]


def bump_level(commits: Iterable[ConventionalCommit]) -> BumpLevel:
    """Return the highest bump level required by ``commits``."""
    level = BumpLevel.NONE
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = BumpLevel.MAJOR
        elif commit.type == "feat":
            candidate = BumpLevel.MINOR
        elif commit.type == "fix":
            candidate = BumpLevel.PATCH
        else:
            candidate = BumpLevel.NONE
        if candidate > level:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next version after ``base`` for ``commits``.

    If no commit requires a release, ``base`` is returned normalized
    (without a leading ``v``).
    """
    current = SemVer.parse(base)
    return str(current.bump(bump_level(commits)))


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject.lower(), commit.raw)


def _entry(commit: ConventionalCommit) -> str:
    if commit.breaking:
        text = commit.breaking_description or commit.subject
    else:
        text = commit.subject
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Sequence[ConventionalCommit],
    *,
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear in the order breaking changes, features, fixes, other
    changes; empty sections are omitted.  Within a section, entries are sorted
    by scope then subject, so the output does not depend on input order.  A
    breaking commit appears only under breaking changes.
    """
    normalized = str(SemVer.parse(version))
    heading = f"## [{normalized}]"
    if date is not None:
        heading += f" - {date}"
    lines = [heading]

    groups: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTION_TITLES}
    for commit in commits:
        groups[commit.section].append(commit)

    for key, title in _SECTION_TITLES:
        items = sorted(groups[key], key=_sort_key)
        if not items:
            continue
        lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry(commit) for commit in items)
    return "\n".join(lines) + "\n"
