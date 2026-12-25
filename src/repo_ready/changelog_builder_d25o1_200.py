"""Conventional Commits parsing with deterministic SemVer and release notes.

- ``parse_commit`` splits one commit message into its Conventional Commits
  parts: ``type``, optional ``scope``, the breaking ``!`` marker, the
  ``subject`` and a ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer.
  Messages that do not follow the convention are returned with
  ``conventional=False`` and never count as breaking or as a release.
- ``bump_level`` and ``next_version`` compute the SemVer bump implied by a
  commit list.  Breaking changes bump MAJOR, ``feat`` bumps MINOR and ``fix``
  bumps PATCH.  Pre-1.0 (``0.y.z``) versions follow the usual 0.x rules: a
  breaking change bumps MINOR and resets PATCH, while ``feat`` and ``fix``
  bump PATCH.  When no commit warrants a release the base version is returned
  unchanged.
- ``render_release_notes`` renders grouped Markdown in the fixed order
  *Breaking changes*, *Features*, *Fixes*, *Other changes*.  Empty groups are
  omitted and commits keep their input order, so the output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_base_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_BASE_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVEL_ORDER = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """The parsed parts of one commit message.

    ``type`` and ``scope`` are lower-cased type / verbatim scope (``None``
    when absent).  For non-conventional messages ``type`` and ``scope`` are
    ``None``, ``breaking`` is ``False`` and ``subject`` is the first line.
    ``breaking_note`` is the text of the ``BREAKING CHANGE`` footer, or
    ``None`` when there is no such footer.
    """

    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    body: str

    def to_dict(self) -> dict[str, object]:
        return {
            "conventional": self.conventional,
            "type": self.type,
            "scope": self.scope,
            "subject": self.subject,
            "breaking": self.breaking,
            "breaking_note": self.breaking_note,
            "body": self.body,
        }


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message`` into a :class:`ConventionalCommit`.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or contains only whitespace.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("commit message must not be empty")

    lines = text.split("\n")
    header = lines[0].strip()
    rest_lines = lines[1:]
    body = "\n".join(rest_lines).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_note=None,
            body=body,
        )

    breaking_note: str | None = None
    if rest_lines:
        footer_lines = [line.strip() for line in rest_lines]
        for line in footer_lines:
            footer = _BREAKING_FOOTER_RE.match(line)
            if footer is not None:
                breaking_note = footer.group("note").strip()
                break
    breaking = match.group("breaking") is not None or breaking_note is not None

    return ConventionalCommit(
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_note=breaking_note,
        body=body,
    )


def parse_base_version(version: str) -> tuple[int, int, int]:
    """Parse a release version ``MAJOR.MINOR.PATCH`` (optional leading ``v``).

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for
    anything else, including pre-release or build suffixes.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _BASE_RE.match(version.strip())
    if match is None:
        raise ValueError(
            f"invalid base version {version!r} (expected MAJOR.MINOR.PATCH)"
        )
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def _coerce_commits(commits: Iterable[str]) -> list[ConventionalCommit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commit messages, not a str")
    parsed: list[ConventionalCommit] = []
    for message in commits:
        parsed.append(parse_commit(message))
    return parsed


def _level_of(commit: ConventionalCommit) -> str | None:
    if not commit.conventional:
        return None
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type == "fix":
        return "patch"
    return None


def bump_level(commits: Sequence[str]) -> str | None:
    """Return the highest bump (``"major"``, ``"minor"`` or ``"patch"``).

    Returns ``None`` when no commit warrants a release.  ``commits`` is an
    iterable of raw commit messages.
    """
    highest: str | None = None
    for commit in _coerce_commits(commits):
        level = _level_of(commit)
        if level is None:
            continue
        if highest is None or _LEVEL_ORDER[level] > _LEVEL_ORDER[highest]:
            highest = level
    return highest


def next_version(base: str, commits: Sequence[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``commits`` is an iterable of raw commit messages.  For ``0.y.z`` bases a
    breaking change bumps MINOR (``0.2.3 -> 0.3.0``) and ``feat``/``fix`` bump
    PATCH (``0.2.3 -> 0.2.4``).  For ``>= 1.0.0`` bases breaking changes bump
    MAJOR, ``feat`` bumps MINOR and ``fix`` bumps PATCH.  Lower bumps reset the
    fields to their right.  With no releasable commit the base is returned as
    ``MAJOR.MINOR.PATCH``.

    Raises :class:`ValueError` for an invalid base version and
    :class:`TypeError` for malformed input.
    """
    major, minor, patch = parse_base_version(base)
    level = bump_level(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        if level == "minor":
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}**: {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(version: str, commits: Sequence[str]) -> str:
    """Render Markdown release notes for ``version`` from raw ``commits``.

    The heading is ``## MAJOR.MINOR.PATCH`` (the version is validated with
    :func:`parse_base_version`).  Sections appear in the order *Breaking
    changes*, *Features*, *Fixes*, *Other changes*; a breaking commit appears
    only in the first section.  Empty sections are omitted.  When there is
    nothing to list the body is ``No notable changes.``.

    Raises :class:`TypeError` / :class:`ValueError` for malformed input.
    """
    major, minor, patch = parse_base_version(version)
    parsed = _coerce_commits(commits)

    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in parsed:
        if commit.breaking:
            breaking.append(_entry(commit))
            if commit.breaking_note:
                breaking.append(f"  - Note: {commit.breaking_note}")
        elif commit.conventional and commit.type == "feat":
            features.append(_entry(commit))
        elif commit.conventional and commit.type == "fix":
            fixes.append(_entry(commit))
        else:
            other.append(_entry(commit))

    sections = [
        ("Breaking changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other changes", other),
    ]
    blocks = [f"## {major}.{minor}.{patch}"]
    rendered = [title for title, items in sections if items]
    if not rendered:
        blocks.append("No notable changes.")
    for title, items in sections:
        if items:
            blocks.append(f"### {title}\n\n" + "\n".join(items))
    return "\n\n".join(blocks) + "\n"
