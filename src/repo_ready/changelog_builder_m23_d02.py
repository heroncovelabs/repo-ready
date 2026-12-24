"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message following the `Conventional Commits
1.0.0 <https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the colon
or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages that do
not follow the convention are still returned, flagged as non-conventional.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps the major version (the minor version while the
  base is ``0.x``, since pre-1.0 releases reserve major bumps for 1.0.0);
- otherwise a ``feat`` bumps the minor version;
- otherwise a ``fix`` bumps the patch version;
- otherwise (only other types or non-conventional commits) the base version
  is returned unchanged.

``render_release_notes`` produces grouped Markdown with sections ordered
breaking changes, features, fixes, then other changes.  Entries within a
section are sorted by scope and subject so the output does not depend on the
order commits are supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<description>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)"
)
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTION_TITLES = (
    ("breaking", "⚠ BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and is ``None`` for non-conventional messages, in
    which case ``subject`` holds the first line of the message as written.
    ``breaking_description`` is the text of a ``BREAKING CHANGE`` footer, if
    any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit ``message`` into a :class:`ConventionalCommit`.

    Raises :class:`TypeError` if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")

    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or description is not None,
        breaking_description=description,
    )


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    This is the bump implied for a version at or above 1.0.0; see
    :func:`next_version` for the pre-1.0 adjustment.
    """
    parsed = _parse_all(commits)
    if any(commit.breaking for commit in parsed):
        return "major"
    if any(commit.type == "feat" for commit in parsed):
        return "minor"
    if any(commit.type == "fix" for commit in parsed):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` given ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``; the
    result never carries the prefix.  Raises :class:`ValueError` for any other
    ``base``.
    """
    match = _VERSION_RE.match(base.strip()) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (
        int(match.group(part)) for part in ("major", "minor", "patch")
    )

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Each commit appears in exactly one section: breaking commits under
    breaking changes, then ``feat`` and ``fix`` commits, and everything else
    (including non-conventional messages) under other changes.  Empty sections
    are omitted.
    """
    heading = f"## {version} ({date})" if date else f"## {version}"
    groups: dict[str, list[ConventionalCommit]] = {
        key: [] for key, _ in _SECTION_TITLES
    }
    for commit in _parse_all(commits):
        groups[_section_key(commit)].append(commit)

    out = [heading]
    for key, title in _SECTION_TITLES:
        entries = sorted(groups[key], key=_sort_key)
        if not entries:
            continue
        out.extend(["", f"### {title}", ""])
        for commit in entries:
            out.extend(_format_entry(key, commit))
    if len(out) == 1:
        out.extend(["", "_No changes._"])
    return "\n".join(out) + "\n"


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the description of the first breaking-change footer, if any."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("description").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_all(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "")


def _format_entry(section: str, commit: ConventionalCommit) -> list[str]:
    if section == "other":
        if not commit.conventional:
            return [f"- {commit.subject}"]
        scope = f"({commit.scope})" if commit.scope else ""
        return [f"- {commit.type}{scope}: {commit.subject}"]

    prefix = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {prefix}{commit.subject}"]
    if section == "breaking" and commit.breaking_description:
        lines.append(f"  - {commit.breaking_description}")
    return lines
