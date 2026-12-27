"""Conventional Commits parser and deterministic SemVer release-note builder.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
following the `Conventional Commits 1.0.0
<https://www.conventionalcommits.org/en/v1.0.0/>`_ grammar::

    <type>[(<scope>)][!]: <subject>

    [body]

    [BREAKING CHANGE: <description>]

Messages whose header does not match the grammar are kept as
non-conventional commits instead of being rejected, so real-world histories
can be processed without filtering.

``next_version`` computes the next semantic version from a base version and
a list of commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y`` (pre-1.0): breaking change -> minor, ``feat``/``fix`` -> patch,
  because the public API is not yet considered stable;
- any other commit (``docs``, ``chore``, non-conventional ...) triggers no
  release and the base version is returned unchanged.

``render_release_notes`` renders grouped Markdown in a fixed section order
(breaking changes, features, fixes, other changes).  Within a section,
commits keep their input order, so identical input always yields identical
output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ConventionalCommit",
    "build_changelog",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<description>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_BUMP_RANK = {"patch": 1, "minor": 2, "major": 3}

# (heading, predicate) pairs in rendering order.  Each commit lands in the
# first section whose predicate matches.
_SECTIONS = (
    ("Breaking changes", lambda c: c.breaking),
    ("Features", lambda c: c.type == "feat"),
    ("Fixes", lambda c: c.type == "fix"),
    ("Other changes", lambda c: True),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the raw first line of the message.  ``breaking`` is set by
    either a ``!`` before the colon or a ``BREAKING CHANGE`` footer;
    ``breaking_description`` holds the footer text when present.
    """

    header: str
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message; raise ``ValueError`` if it is empty."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    body_lines = lines[1:]
    body = "\n".join(body_lines).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(header=header, subject=header, body=body)

    breaking_description = _breaking_footer(body_lines)
    scope = match.group("scope")
    return ConventionalCommit(
        header=header,
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The description continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("description").strip()]
        for follow in body_lines[index + 1 :]:
            if not follow.strip() or _FOOTER_TOKEN_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    major = _parse_version(base_version)[0]
    best: str | None = None
    for commit in _coerce(commits):
        if commit.breaking:
            level = "major" if major > 0 else "minor"
        elif commit.type == "feat":
            level = "minor" if major > 0 else "patch"
        elif commit.type == "fix":
            level = "patch"
        else:
            continue
        if best is None or _BUMP_RANK[level] > _BUMP_RANK[best]:
            best = level
    return best


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    A leading ``v`` on the base version is accepted and dropped.
    """
    major, minor, patch = _parse_version(base_version)
    level = bump_level(base_version, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty sections are omitted; ``date`` is appended to the heading when
    given (it is never read from the clock, to keep output deterministic).
    """
    grouped: dict[str, list[ConventionalCommit]] = {name: [] for name, _ in _SECTIONS}
    for commit in _coerce(commits):
        name = next(name for name, matches in _SECTIONS if matches(commit))
        grouped[name].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for name, _ in _SECTIONS:
        if not grouped[name]:
            continue
        lines += ["", f"### {name}", ""]
        for commit in grouped[name]:
            lines.extend(_render_entry(commit, other=name == "Other changes"))
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"


def _render_entry(commit: ConventionalCommit, *, other: bool) -> list[str]:
    if other:
        return [f"- {commit.header}"]
    scope = f"**{commit.scope}:** " if commit.scope else ""
    entry = [f"- {scope}{commit.subject}"]
    if commit.breaking_description:
        entry.append(f"  - {commit.breaking_description}")
    return entry


def build_changelog(
    base_version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> dict[str, Any]:
    """Return ``{"version", "bump", "notes"}`` for the release after ``base_version``."""
    parsed = _coerce(commits)
    version = next_version(base_version, parsed)
    return {
        "version": version,
        "bump": bump_level(base_version, parsed),
        "notes": render_release_notes(version, parsed, date),
    }
