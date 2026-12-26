"""Conventional Commits parsing and deterministic SemVer release building.

``parse_commit`` turns one commit message into a :class:`ConventionalCommit`.
Messages that do not follow the Conventional Commits header format are kept
with ``conventional=False`` and an empty ``type`` so they are never lost.

``compute_next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a
base version and a list of commits:

- a breaking change (``type!:`` or a ``BREAKING CHANGE:`` footer) is a major
  bump, except while the base is ``0.x``, where it is a minor bump;
- a ``feat`` commit is a minor bump, except while the base is ``0.x``, where
  it is a patch bump (pre-1.0 software may change its API in minor releases);
- a ``fix`` or ``perf`` commit is a patch bump;
- anything else leaves the version unchanged (bump ``"none"``).

``render_release_notes`` produces grouped Markdown with the sections
*Breaking Changes*, *Features*, *Fixes* and *Other Changes*, in that order.
Empty sections are omitted and commits keep their input order inside a section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_commits",
    "compute_next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_RE = re.compile(r"^(?P<key>[A-Za-z][A-Za-z-]*)(?:: | #)(?P<value>.*)$")
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` is lower-cased; ``scope`` is ``None`` when absent. ``breaking``
    is true for a ``!`` marker or a ``BREAKING CHANGE`` footer, and
    ``breaking_description`` holds the footer text (or the subject when only
    the ``!`` marker is present). ``conventional`` is false for messages that
    do not match the header format; their ``subject`` is the first line.
    """

    raw: str
    conventional: bool
    type: str = ""
    scope: str | None = None
    subject: str = ""
    body: str = ""
    breaking: bool = False
    breaking_description: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def _validate_message(message: object) -> str:
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")
    return message


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message`` into a :class:`ConventionalCommit`.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for empty or whitespace-only messages.
    """
    text = _validate_message(message).replace("\r\n", "\n").strip("\n")
    lines = text.split("\n")
    first = lines[0].strip()
    rest = lines[1:]
    body_lines = rest[1:] if rest and not rest[0].strip() else rest
    body = "\n".join(body_lines).strip("\n")

    header = _HEADER_RE.match(first)
    subject = header.group("subject").strip() if header else ""
    if header is None or not subject:
        return ConventionalCommit(
            raw=message, conventional=False, subject=first, body=body
        )

    footers: list[tuple[str, str]] = []
    breaking_text: str | None = None
    for line in body_lines:
        footer = _BREAKING_FOOTER_RE.match(line.strip())
        if footer is not None:
            breaking_text = footer.group("text").strip()
            footers.append(("BREAKING CHANGE", breaking_text))
            continue
        footer = _FOOTER_RE.match(line.strip())
        if footer is not None:
            footers.append((footer.group("key"), footer.group("value").strip()))

    is_breaking = bool(header.group("breaking")) or breaking_text is not None
    description = ""
    if is_breaking:
        description = breaking_text if breaking_text else subject

    scope = header.group("scope")
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=header.group("type").lower(),
        scope=scope,
        subject=subject,
        body=body,
        breaking=is_breaking,
        breaking_description=description,
        footers=tuple(footers),
    )


def parse_commits(messages: Iterable[str]) -> list[ConventionalCommit]:
    """Parse every message in ``messages``, preserving order.

    Raises :class:`TypeError` if ``messages`` is a bare string or yields a
    non-string item, and :class:`ValueError` for empty messages.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not a str")
    return [parse_commit(message) for message in messages]


_NONE, _PATCH, _MINOR, _MAJOR = 0, 1, 2, 3
_BUMP_NAMES = {_NONE: "none", _PATCH: "patch", _MINOR: "minor", _MAJOR: "major"}


def _parse_base_version(base_version: object) -> tuple[int, int, int]:
    if not isinstance(base_version, str):
        raise TypeError("base_version must be a str")
    match = _SEMVER_RE.match(base_version.strip())
    if match is None:
        raise ValueError(
            f"base_version must be MAJOR.MINOR.PATCH, got {base_version!r}"
        )
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def _validate_commits(commits: Iterable[ConventionalCommit]) -> list[ConventionalCommit]:
    checked = list(commits)
    for commit in checked:
        if not isinstance(commit, ConventionalCommit):
            raise TypeError("commits must contain ConventionalCommit objects")
    return checked


def _commit_level(commit: ConventionalCommit, pre_1_0: bool) -> int:
    if commit.breaking:
        return _MINOR if pre_1_0 else _MAJOR
    if commit.type == "feat":
        return _PATCH if pre_1_0 else _MINOR
    if commit.type in ("fix", "perf"):
        return _PATCH
    return _NONE


def _bump(version: tuple[int, int, int], level: int) -> tuple[int, int, int]:
    major, minor, patch = version
    if level == _MAJOR:
        return (major + 1, 0, 0)
    if level == _MINOR:
        return (major, minor + 1, 0)
    if level == _PATCH:
        return (major, minor, patch + 1)
    return version


def _bump_and_version(
    base_version: str, commits: Iterable[ConventionalCommit]
) -> tuple[str, str]:
    version = _parse_base_version(base_version)
    checked = _validate_commits(commits)
    pre_1_0 = version[0] == 0
    level = max((_commit_level(c, pre_1_0) for c in checked), default=_NONE)
    new = _bump(version, level)
    return ".".join(str(part) for part in new), _BUMP_NAMES[level]


def compute_next_version(base_version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``commits`` must be :class:`ConventionalCommit` objects. The highest bump
    wins: breaking changes bump major (minor while the base is ``0.x``),
    ``feat`` bumps minor (patch while ``0.x``), ``fix``/``perf`` bump patch,
    and anything else leaves the version unchanged.

    Raises :class:`TypeError` for a non-string base or non-commit items and
    :class:`ValueError` for a base that is not ``MAJOR.MINOR.PATCH``.
    """
    return _bump_and_version(base_version, commits)[0]


def _entry(commit: ConventionalCommit) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{commit.subject}"


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(
    commits: Iterable[ConventionalCommit], version: str | None = None
) -> str:
    """Render deterministic grouped Markdown release notes.

    The heading is ``## <version>`` when ``version`` is given. Sections are
    *Breaking Changes*, *Features*, *Fixes* and *Other Changes*, in that
    order; empty sections are omitted and commits keep their input order.
    A breaking commit appears only under *Breaking Changes*. Non-conventional
    commits are listed under *Other Changes* using their first line.

    Raises :class:`TypeError` for non-commit items or a non-string version and
    :class:`ValueError` for an empty version string.
    """
    checked = _validate_commits(commits)
    lines: list[str] = []
    if version is not None:
        if not isinstance(version, str):
            raise TypeError("version must be a str or None")
        if not version.strip():
            raise ValueError("version must not be empty")
        lines.append(f"## {version.strip()}")

    buckets: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in checked:
        buckets[_section_key(commit)].append(commit)

    for key, title in _SECTIONS:
        if not buckets[key]:
            continue
        if lines:
            lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        for commit in buckets[key]:
            entry = _entry(commit)
            if key == "breaking" and commit.breaking_description and (
                commit.breaking_description != commit.subject
            ):
                entry += f" ({commit.breaking_description})"
            lines.append(entry)
    return "\n".join(lines) + "\n" if lines else ""


def build_release(
    base_version: str, messages: Iterable[str], version: str | None = None
) -> dict[str, object]:
    """Parse ``messages`` and build the next release.

    Returns a dict with ``version`` (the next version), ``bump`` (``"major"``,
    ``"minor"``, ``"patch"`` or ``"none"``), ``commits`` (the parsed commits)
    and ``notes`` (Markdown from :func:`render_release_notes`, headed by the
    next version unless ``version`` overrides the heading).
    """
    commits = parse_commits(messages)
    next_version, bump = _bump_and_version(base_version, commits)
    heading = version if version is not None else next_version
    return {
        "version": next_version,
        "bump": bump,
        "commits": commits,
        "notes": render_release_notes(commits, heading),
    }
