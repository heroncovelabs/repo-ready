"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`Commit` following the
`Conventional Commits <https://www.conventionalcommits.org/>`_ grammar::

    <type>[(<scope>)][!]: <subject>

    [body]

    [BREAKING CHANGE: <description>]

Messages whose header does not match are kept as non-conventional commits
(``conventional`` is ``False``) so they still appear in release notes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base version:

- ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix``/``perf`` -> patch;
- ``0.x.y`` (pre-1.0, where the minor number carries compatibility):
  breaking -> minor, ``feat``/``fix``/``perf`` -> patch.

Any other commits leave the version unchanged.

``render_release_notes`` produces Markdown grouped, in this order, into
Breaking Changes, Features, Bug Fixes and Other Changes.  Entries within a
group are sorted by scope and subject, so the output does not depend on the
order commits are supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*?)\s*$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Bug Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (_SECTION_BREAKING, _SECTION_FEATURES, _SECTION_FIXES, _SECTION_OTHER)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For non-conventional commits ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first message line.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = False


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    breaking_note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    note: list[str] | None = None
    for line in lines:
        if note is None:
            footer = _BREAKING_FOOTER_RE.match(line)
            if footer is not None:
                note = [footer.group("note")] if footer.group("note") else []
        elif not line.strip() or _FOOTER_TOKEN_RE.match(line):
            break
        else:
            note.append(line.strip())
    if note is None:
        return None
    return " ".join(note)


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the next version after ``base`` implied by ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is dropped from the result.  Raises :class:`ValueError` otherwise.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    commits = list(commits)
    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type == "feat" for commit in commits)
    fix = any(commit.type in _PATCH_TYPES for commit in commits)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
    else:
        if breaking:
            return f"{major + 1}.0.0"
        if feature:
            return f"{major}.{minor + 1}.0"
        if fix:
            return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return _SECTION_BREAKING
    if commit.type == "feat":
        return _SECTION_FEATURES
    if commit.type in _PATCH_TYPES:
        return _SECTION_FIXES
    return _SECTION_OTHER


def _entry(commit: Commit, section: str) -> str:
    label = commit.scope
    if section == _SECTION_OTHER and commit.type is not None:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    text = commit.breaking_note or commit.subject
    return f"- **{label}:** {text}" if label else f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[Commit]] = {name: [] for name in _SECTION_ORDER}
    for commit in commits:
        grouped[_section(commit)].append(commit)

    out = [f"## {version}", ""]
    for name in _SECTION_ORDER:
        entries = sorted(
            grouped[name],
            key=lambda c: (c.scope or "", c.type or "", c.subject, c.breaking_note or ""),
        )
        if not entries:
            continue
        out.append(f"### {name}")
        out.append("")
        out.extend(_entry(commit, name) for commit in entries)
        out.append("")
    if len(out) == 2:
        out.extend(["_No changes._", ""])
    return "\n".join(out)
