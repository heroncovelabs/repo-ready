"""Conventional Commits parsing, SemVer next-version and release notes.

``parse_commit`` reads a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention::

    <type>[(<scope>)][!]: <subject>

    [body]

    [BREAKING CHANGE: <note>]

and returns a :class:`ConventionalCommit`, or ``None`` when the header does
not follow the convention.

``next_version`` bumps a ``MAJOR.MINOR.PATCH`` base version from a list of
commit messages: a breaking change bumps major, ``feat`` bumps minor and
``fix`` bumps patch.  While the major version is ``0`` (pre-1.0) every bump
is shifted down one level: breaking changes bump minor and features bump
patch.  Without any release-worthy commit the base version is returned.

``render_release_notes`` renders grouped Markdown in a fixed section order
(breaking changes, features, fixes, other changes).  Entries within a
section are sorted by scope and text so the output does not depend on the
order of the input commits.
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
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>.+)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_NONE, _PATCH, _MINOR, _MAJOR = range(4)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if it is not a Conventional Commit."""
    lines = message.strip().splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None
    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip()
        if not scope:
            return None
    subject = match.group("subject").strip()
    if not subject:
        return None
    notes = _breaking_notes(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=subject,
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(body_lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer values, including continuation lines."""
    notes: list[list[str]] = []
    collecting = False
    for line in body_lines:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            notes.append([footer.group("note").strip()])
            collecting = True
        elif _FOOTER_TOKEN_RE.match(line):
            collecting = False
        elif collecting:
            notes[-1].append(line.strip())
    joined = (" ".join(part for part in note if part) for note in notes)
    return tuple(note for note in joined if note)


def _bump_level(commit: ConventionalCommit | None) -> int:
    if commit is None:
        return _NONE
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return _NONE


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    A leading ``v`` on ``base_version`` is accepted and dropped from the
    result.  Raises :class:`ValueError` for anything else that is not a plain
    ``MAJOR.MINOR.PATCH`` version.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    level = max((_bump_level(parse_commit(m)) for m in messages), default=_NONE)
    if major == 0 and level > _PATCH:
        level -= 1

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _format_entry(entry: tuple[str, str]) -> str:
    scope, text = entry
    return f"- **{scope}:** {text}" if scope else f"- {text}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit messages.

    Each commit is listed in exactly one section: breaking commits (with
    their ``BREAKING CHANGE`` notes, or the subject when there are none)
    under *Breaking Changes*, ``feat`` under *Features*, ``fix`` under
    *Fixes*, and every other commit, conventional or not, under *Other
    Changes*.  Empty sections are omitted.
    """
    groups: dict[str, list[tuple[str, str]]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            first_line = message.strip().split("\n", 1)[0].strip()
            if first_line:
                groups["other"].append(("", first_line))
            continue
        scope = commit.scope or ""
        if commit.breaking:
            for note in commit.breaking_notes or (commit.subject,):
                groups["breaking"].append((scope, note))
        elif commit.type in ("feat", "fix"):
            groups[commit.type].append((scope, commit.subject))
        else:
            groups["other"].append((scope, commit.subject))

    lines = [f"## {version}"]
    for key, title in _SECTIONS:
        if groups[key]:
            lines += ["", f"### {title}", ""]
            lines += [_format_entry(entry) for entry in sorted(groups[key])]
    if len(lines) == 1:
        lines += ["", "No changes."]
    return "\n".join(lines) + "\n"
