"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the colon
or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages whose
header does not follow the convention are still returned, flagged with
``conventional=False``.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- otherwise any ``feat`` bumps MINOR;
- otherwise any ``fix`` or ``perf`` bumps PATCH;
- otherwise the base version is returned unchanged.

``render_release_notes`` renders Markdown grouped, in this order, into
breaking changes, features, fixes and other changes.  Each commit appears in
exactly one group and entries within a group are sorted, so the output does
not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})

_BREAKING_HEADING = "### Breaking Changes"
_FEATURES_HEADING = "### Features"
_FIXES_HEADING = "### Bug Fixes"
_OTHER_HEADING = "### Other Changes"


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first non-blank line.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message.

    Raises :class:`ValueError` if the message is blank.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    scope = match.group("scope") if match else None
    if match is None or (scope is not None and not scope.strip()):
        return ConventionalCommit(subject=header, conventional=False)

    breaking_description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer in ``lines``.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``, which is not kept in the result.
    Raises :class:`ValueError` if ``base`` is not a plain release version.
    """
    match = _VERSION_RE.match(base.strip().removeprefix("v"))
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = [c for c in _coerce(commits) if c.conventional]
    if any(c.breaking for c in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type == "feat" for c in parsed):
        return f"{major}.{minor + 1}.0"
    if any(c.type in _PATCH_TYPES for c in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty groups are omitted; with no commits at all the body reads
    ``No changes.``.  ``date`` (for example ``2026-01-02``) is appended to the
    heading when given.
    """
    groups: dict[str, list[tuple[tuple[str, str], str]]] = {
        _BREAKING_HEADING: [],
        _FEATURES_HEADING: [],
        _FIXES_HEADING: [],
        _OTHER_HEADING: [],
    }
    for commit in _coerce(commits):
        if commit.breaking:
            heading = _BREAKING_HEADING
            text = commit.breaking_description or commit.subject
        elif commit.type == "feat":
            heading, text = _FEATURES_HEADING, commit.subject
        elif commit.type == "fix":
            heading, text = _FIXES_HEADING, commit.subject
        else:
            heading, text = _OTHER_HEADING, commit.subject
        groups[heading].append(((commit.scope or "", text), _entry(commit, text)))

    title = f"## {version} ({date})" if date else f"## {version}"
    sections = [title]
    for heading, entries in groups.items():
        if entries:
            sections.append(heading)
            sections.append("\n".join(entry for _, entry in sorted(entries)))
    if len(sections) == 1:
        sections.append("No changes.")
    return "\n\n".join(sections) + "\n"
