"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` splits a commit message into its Conventional Commits
  parts: ``type``, optional ``scope``, the ``!`` breaking marker, the
  ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer and the subject.  Messages
  that do not follow the convention are returned with ``conventional=False``
  and are never treated as features, fixes or breaking changes (unless they
  carry a breaking-change footer).
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list.  While the major version is ``0`` (pre-1.0), a breaking
  change bumps the minor version and features/fixes bump the patch version,
  as no compatibility promise exists yet.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.

Everything is pure and deterministic: no clock, no environment, no I/O.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "SemVer",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

BumpLevel = str  # one of "major", "minor", "patch" or None when nothing releasable

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_TOKEN_RE = re.compile(
    r"^(?P<token>[A-Za-z][A-Za-z-]*|BREAKING[ -]CHANGE)(?::[ \t]?|[ \t]+#)"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Bug Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (_SECTION_BREAKING, _SECTION_FEATURES, _SECTION_FIXES, _SECTION_OTHER)


@dataclass(frozen=True)
class ConventionalCommit:
    """The parsed parts of one commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, in
    which case ``subject`` is the first line of the message.
    ``breaking_description`` holds the text of the ``BREAKING CHANGE`` footer
    (empty string when the footer has no text).
    """

    raw: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    subject: str = ""
    body: str = ""
    breaking: bool = False
    breaking_description: Optional[str] = None
    footers: tuple = ()


@dataclass(frozen=True)
class SemVer:
    """A parsed ``MAJOR.MINOR.PATCH`` version."""

    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


def parse_version(version: str) -> SemVer:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``).

    Raises :class:`ValueError` for anything else, including pre-release or
    build metadata, which this builder does not bump from.
    """
    match = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return SemVer(major, minor, patch)


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip()
    body_lines, footer_lines = _split_body_and_footers(lines[1:])
    body = "\n".join(body_lines).strip()
    footers = _parse_footers(footer_lines)
    breaking_footers = [value for token, value in footers if token in _BREAKING_TOKENS]
    breaking_description = " ".join(breaking_footers).strip() if breaking_footers else None

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            raw=message,
            conventional=False,
            subject=header,
            body=body,
            breaking=breaking_description is not None,
            breaking_description=breaking_description,
            footers=tuple(footers),
        )

    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        body=body,
        breaking=match.group("bang") is not None or breaking_description is not None,
        breaking_description=breaking_description,
        footers=tuple(footers),
    )


def _split_body_and_footers(rest: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split the lines after the header into body and footer block.

    The footer block starts at the first footer-looking line that is either
    the first line after the header or follows a blank line.
    """
    for index, line in enumerate(rest):
        if _is_footer_start(line) and (index == 0 or not rest[index - 1].strip()):
            return list(rest[:index]), list(rest[index:])
    return list(rest), []


def _is_footer_start(line: str) -> bool:
    return bool(_FOOTER_TOKEN_RE.match(line))


def _parse_footers(lines: Sequence[str]) -> list[tuple[str, str]]:
    """Return ``(token, value)`` pairs.

    A footer starts with a ``Token: value`` or ``Token #value`` line.
    Non-blank lines that are not token lines continue the previous footer.
    Blank lines end the current footer.
    """
    footers: list[list[str]] = []  # [token, value_part, ...]
    open_footer = False
    for line in lines:
        if not line.strip():
            open_footer = False
            continue
        token_match = _FOOTER_TOKEN_RE.match(line)
        if token_match:
            value = line[token_match.end():].strip()
            footers.append([token_match.group("token"), value])
            open_footer = True
        elif open_footer:
            footers[-1].append(line.strip())
    return [(item[0], " ".join(part for part in item[1:] if part)) for item in footers]


def bump_level(commits: Iterable[ConventionalCommit], base_major: int = 1) -> BumpLevel:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None``.

    ``base_major`` selects the pre-1.0 rules when it is ``0``: a breaking
    change then yields ``"minor"`` and features/fixes yield ``"patch"``.
    """
    level: BumpLevel = None
    for commit in commits:
        if commit.breaking:
            if base_major == 0:
                candidate = "minor"
            else:
                return "major"
        elif commit.conventional and commit.type == "feat":
            candidate = "minor" if base_major != 0 else "patch"
        elif commit.conventional and commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if level is None or _RANK[candidate] > _RANK[level]:
            level = candidate
    return level


_RANK = {"patch": 1, "minor": 2, "major": 3}


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next version after ``base`` for ``commits``.

    When no commit is releasable (no breaking change, feature or fix) the
    base version is returned unchanged.  Bumping resets lower components.
    """
    current = parse_version(base)
    level = bump_level(commits, base_major=current.major)
    if level == "major":
        return str(SemVer(current.major + 1, 0, 0))
    if level == "minor":
        return str(SemVer(current.major, current.minor + 1, 0))
    if level == "patch":
        return str(SemVer(current.major, current.minor, current.patch + 1))
    return str(current)


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return _SECTION_BREAKING
    if commit.conventional and commit.type == "feat":
        return _SECTION_FEATURES
    if commit.conventional and commit.type == "fix":
        return _SECTION_FIXES
    return _SECTION_OTHER


def _entry_for(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.breaking and commit.breaking_description:
        text = commit.breaking_description
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return ((commit.scope or "").lower(), _entry_for(commit).lower(), commit.raw)


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears in exactly one section.  Sections are ordered as
    breaking changes, features, bug fixes, other changes; empty sections are
    omitted and entries within a section are sorted for determinism.
    ``date`` (``YYYY-MM-DD``) is optional and only rendered when given.
    """
    parse_version(version)
    heading = f"## [{version.lstrip('v')}]"
    if date:
        heading += f" - {date}"
    grouped: dict[str, list[ConventionalCommit]] = {name: [] for name in _SECTION_ORDER}
    for commit in commits:
        grouped[_section_for(commit)].append(commit)

    lines = [heading, ""]
    for name in _SECTION_ORDER:
        items = sorted(grouped[name], key=_sort_key)
        if not items:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.extend(_entry_for(item) for item in items)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
