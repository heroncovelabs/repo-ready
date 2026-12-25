"""Conventional Commits parsing, SemVer bumping and release-note rendering.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, breaking marker (``!`` after the type/scope or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages that do not follow the
convention are still returned, flagged as non-conventional, so they can be
listed under "Other Changes".

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- any breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- otherwise any ``feat`` bumps MINOR (PATCH while the base is ``0.x``);
- otherwise any ``fix`` or ``perf`` bumps PATCH;
- otherwise the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped, in this order, into
breaking changes, features, bug fixes and other changes.  Empty groups are
omitted and entries inside a group are sorted by scope then subject, so the
output does not depend on the order the commits were supplied in.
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
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<breaking>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]|[ \t]#)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTIONS = (
    ("breaking", "⚠ BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``scope`` is ``None`` when absent.  For a
    non-conventional message ``type`` is ``None``, ``conventional`` is false
    and ``subject`` is the message's first line.  ``breaking_notes`` holds the
    text of every ``BREAKING CHANGE`` footer, whitespace-collapsed.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()
    body: str = ""
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    rest = lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None, scope=None, subject=header, body=body, conventional=False
        )

    notes = _breaking_notes(rest)
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("breaking")) or bool(notes),
        breaking_notes=notes,
        body=body,
    )


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer values from the lines after the header.

    A footer value continues over following lines until a blank line or the
    next footer token.
    """
    notes: list[str] = []
    current: list[str] | None = None
    for line in lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None or not line.strip():
            if current:
                notes.append(" ".join(" ".join(current).split()))
            current = None
            if footer is not None and footer.group("token") in _BREAKING_TOKENS:
                current = [footer.group("value")]
        elif current is not None:
            current.append(line)
    if current:
        notes.append(" ".join(" ".join(current).split()))
    return tuple(note for note in notes if note)


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    This is the level implied by the commits alone, before any ``0.x``
    adjustment applied by :func:`next_version`.
    """
    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        return "major"
    if any(c.type == "feat" for c in parsed):
        return "minor"
    if any(c.type in _PATCH_TYPES for c in parsed):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    While ``base`` is below ``1.0.0`` every bump is shifted down one level:
    breaking changes bump MINOR and features bump PATCH.

    Raises :class:`ValueError` if ``base`` is not a plain ``MAJOR.MINOR.PATCH``
    version.
    """
    match = _VERSION_RE.match(base)
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if major == 0:
        level = {"major": "minor", "minor": "patch"}.get(level, level)

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit) -> list[str]:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {prefix}{commit.subject}"]
    lines.extend(f"  - {note}" for note in commit.breaking_notes)
    return lines


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one group: breaking changes first, then
    features, bug fixes and everything else (including non-conventional
    commits).  Breaking-change footer text is listed beneath its entry.
    """
    groups: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        if commit.subject:
            groups[_section_key(commit)].append(commit)

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading]
    for key, title in _SECTIONS:
        entries = sorted(
            groups[key], key=lambda c: (c.scope or "", c.subject, c.breaking_notes)
        )
        if not entries:
            continue
        out.extend(["", f"### {title}", ""])
        for commit in entries:
            out.extend(_entry(commit))
    return "\n".join(out) + "\n"
