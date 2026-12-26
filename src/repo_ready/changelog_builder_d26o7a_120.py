"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` splits a commit message into its Conventional Commits
  parts (type, optional scope, ``!`` breaking marker, description, body and
  footers, including ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footers).
  Messages that do not follow the convention are returned with
  ``conventional=False`` instead of raising.
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list.  Breaking changes bump the major version; features bump
  the minor version; fixes bump the patch version.  While the major version
  is ``0`` (pre-1.0, where the public API is unstable) breaking changes bump
  the minor version instead, and features and fixes bump the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.

Every function is pure and deterministic: the same inputs always produce the
same output, and commits keep the order in which they were supplied.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]?| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Fixes"
_SECTION_OTHER = "Other Changes"


@dataclass(frozen=True)
class ConventionalCommit:
    """The parsed parts of one commit message.

    For a non-conventional message ``conventional`` is ``False``, ``type`` and
    ``scope`` are ``None``, ``description`` is the first line of the message,
    and ``breaking`` is only ``True`` when a ``BREAKING CHANGE`` footer exists.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    description: str
    body: str
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    breaking: bool = False
    breaking_description: str | None = None


def _split_footers(lines: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split trailing footer paragraphs off the body lines.

    Footers are the final blank-line-separated paragraph(s) whose first line
    matches the footer syntax.  Continuation lines join the preceding footer.
    """
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)

    footers: list[tuple[str, str]] = []
    footer_count = 0
    for paragraph in reversed(paragraphs):
        if _FOOTER_RE.match(paragraph[0]) is None:
            break
        footer_count += 1
        parsed: list[tuple[str, str]] = []
        for line in paragraph:
            match = _FOOTER_RE.match(line)
            if match is not None:
                parsed.append((match.group("token"), match.group("value").strip()))
            else:
                token, value = parsed[-1]
                parsed[-1] = (token, f"{value}\n{line.strip()}".strip())
        footers = parsed + footers

    if footer_count == 0:
        return lines, []
    body_paragraphs = paragraphs[: len(paragraphs) - footer_count]
    body_lines: list[str] = []
    for paragraph in body_paragraphs:
        if body_lines:
            body_lines.append("")
        body_lines.extend(paragraph)
    return body_lines, footers


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    # Separate footers from the body, then detect breaking changes.
    body_lines, footers = _split_footers(rest)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    body = "\n".join(body_lines).strip()

    breaking_description: str | None = None
    for token, value in footers:
        if token in _BREAKING_TOKENS:
            breaking_description = value
            break
    footer_breaking = breaking_description is not None

    match = _HEADER_RE.match(header)
    if match is None or not match.group("description").strip():
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            description=header,
            body=body,
            footers=tuple(footers),
            breaking=footer_breaking,
            breaking_description=breaking_description,
        )

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        description=match.group("description").strip(),
        body=body,
        footers=tuple(footers),
        breaking=footer_breaking or match.group("breaking") == "!",
        breaking_description=breaking_description,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(base: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Return the next version after ``base`` for the given commits.

    Plain strings are parsed with :func:`parse_commit`.  If no commit calls
    for a release, ``base`` is returned unchanged (normalised without ``v``).
    """
    major, minor, patch = parse_version(base)
    parsed = [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]

    breaking = any(c.breaking for c in parsed)
    features = any(c.conventional and c.type == "feat" for c in parsed)
    fixes = any(c.conventional and c.type == "fix" for c in parsed)

    if major == 0:
        # Pre-1.0: breaking changes move the minor version; features and
        # fixes move the patch version.
        if breaking:
            return f"0.{minor + 1}.0"
        if features or fixes:
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch}"

    if breaking:
        return f"{major + 1}.0.0"
    if features:
        return f"{major}.{minor + 1}.0"
    if fixes:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.conventional and commit.scope:
        text = f"**{commit.scope}**: {commit.description}"
    else:
        text = commit.description
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Render Markdown release notes for ``version`` grouped by change kind.

    Sections appear in the order Breaking Changes, Features, Fixes, Other
    Changes; empty sections are omitted.  A commit with a breaking marker or
    footer appears only under Breaking Changes.  Non-conventional commits and
    commits of other types go under Other Changes.  Within a section, commits
    keep their input order.
    """
    parsed = [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]

    sections: dict[str, list[str]] = {
        _SECTION_BREAKING: [],
        _SECTION_FEATURES: [],
        _SECTION_FIXES: [],
        _SECTION_OTHER: [],
    }
    for commit in parsed:
        if commit.breaking:
            section = _SECTION_BREAKING
        elif commit.conventional and commit.type == "feat":
            section = _SECTION_FEATURES
        elif commit.conventional and commit.type == "fix":
            section = _SECTION_FIXES
        else:
            section = _SECTION_OTHER
        sections[section].append(_entry(commit))

    lines = [f"## {version}", ""]
    for title, entries in sections.items():
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(entries)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
