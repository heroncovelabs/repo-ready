"""Conventional Commits parsing and deterministic SemVer changelog building.

- :func:`parse_commit` turns one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  subject, and ``BREAKING CHANGE`` footers).  Messages that do not follow the
  convention are kept with ``conventional=False`` and never bump the version.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a commit list.  Breaking changes bump the major version
  once the project is ``>= 1.0.0``.  While the project is ``0.x`` the
  pre-1.0 convention applies: breaking changes bump the minor version and
  features/fixes bump the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in a
  fixed order: breaking changes, features, fixes, other changes.

Everything is pure and deterministic: the same inputs always give the same
output, and no clock or environment is consulted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "bump_level",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]?|[ \t]+#)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

# Sections in rendering order, as (title, bucket-key).
_SECTIONS = (
    ("Breaking Changes", "breaking"),
    ("Features", "feat"),
    ("Fixes", "fix"),
    ("Other Changes", "other"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message."""

    raw: str
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default=())

    @property
    def conventional(self) -> bool:
        """True when the message follows the Conventional Commits header format."""
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`.

    A message whose first line does not match ``type(scope)!: subject`` is
    returned with ``type=None`` and ``conventional=False``; its first line is
    kept as the subject.  A breaking change is flagged either by a ``!`` before
    the colon or by a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(raw=message, subject=header, body="\n".join(rest).strip("\n"))

    body_lines, footers = _split_body_and_footers(rest)
    breaking_notes = [value for token, value in footers if token == "BREAKING CHANGE"]
    breaking = bool(match.group("bang")) or bool(breaking_notes)
    description = None
    if breaking_notes:
        description = breaking_notes[0]
    elif breaking:
        description = match.group("subject").strip()

    scope = match.group("scope")
    return ConventionalCommit(
        raw=message,
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=breaking,
        breaking_description=description,
        body="\n".join(body_lines).strip("\n"),
        footers=tuple(footers),
    )


def _split_body_and_footers(lines: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the header into body lines and footers.

    Footers only start after a blank line, as in the Conventional Commits spec.
    Lines that do not start a new footer continue the previous footer.
    """
    # Find the start of the footer block: the first footer-looking line that
    # follows a blank line (or is the first line after the header).
    footer_start = None
    for index, line in enumerate(lines):
        if _FOOTER_RE.match(line) and (index == 0 or lines[index - 1].strip() == ""):
            footer_start = index
            break
    if footer_start is None:
        return list(lines), []

    body = list(lines[:footer_start])
    while body and body[-1].strip() == "":
        body.pop()
    footers: list[tuple[str, str]] = []
    for line in lines[footer_start:]:
        match = _FOOTER_RE.match(line)
        if match is not None:
            token = match.group("token")
            if token in ("BREAKING-CHANGE", "BREAKING CHANGE"):
                token = "BREAKING CHANGE"
            footers.append((token, match.group("value").strip()))
        elif line.strip() == "":
            continue
        elif footers:
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + line.strip()).strip())
        else:
            body.append(line)
    return body, footers


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed) into a tuple.

    Raises :class:`ValueError` for anything else, including pre-release or
    build-metadata suffixes.
    """
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the bump that ``commits`` requires on ``base``.

    One of ``"major"``, ``"minor"``, ``"patch"`` or ``"none"``.  Only parsed
    conventional commits count; a breaking change is a major bump on ``>= 1.0.0``
    and a minor bump on ``0.x``.
    """
    major, _, _ = parse_version(base)
    levels = {"none": 0, "patch": 1, "minor": 2, "major": 3}
    best = "none"
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            level = "major" if major >= 1 else "minor"
        elif commit.type == "feat":
            level = "minor" if major >= 1 else "patch"
        elif commit.type == "fix":
            level = "patch"
        else:
            continue
        if levels[level] > levels[best]:
            best = level
    return best


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next version after ``base`` for ``commits``.

    If no commit requires a release the base version is returned unchanged.
    The result never carries a ``v`` prefix.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(base, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections appear in this order, and empty sections are omitted:
    ``Breaking Changes``, ``Features``, ``Fixes``, ``Other Changes``.  A
    breaking commit is listed only under ``Breaking Changes``.  Non-conventional
    commits and other types (``docs``, ``chore``, ...) go under ``Other Changes``.
    Entries keep the order of ``commits``.
    """
    buckets: dict[str, list[str]] = {key: [] for _, key in _SECTIONS}
    for commit in commits:
        entry = _format_entry(commit)
        if commit.breaking:
            buckets["breaking"].append(_format_breaking(commit))
        elif commit.type == "feat":
            buckets["feat"].append(entry)
        elif commit.type == "fix":
            buckets["fix"].append(entry)
        else:
            buckets["other"].append(entry)

    lines = [f"## {version}"]
    for title, key in _SECTIONS:
        if not buckets[key]:
            continue
        lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(buckets[key])
    return "\n".join(lines) + "\n"


def _scope_prefix(commit: ConventionalCommit) -> str:
    return f"**{commit.scope}:** " if commit.scope else ""


def _format_entry(commit: ConventionalCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if commit.type in ("feat", "fix"):
        return f"- {_scope_prefix(commit)}{commit.subject}"
    scope = f"({commit.scope})" if commit.scope else ""
    return f"- {commit.type}{scope}: {commit.subject}"


def _format_breaking(commit: ConventionalCommit) -> str:
    description = (commit.breaking_description or commit.subject).replace("\n", " ")
    return f"- {_scope_prefix(commit)}{description}"
