"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope,
breaking marker (``!`` in the header or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
follow the convention are kept as non-conventional commits so they still
show up in release notes.

``bump_level`` and ``next_version`` derive the next semantic version:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR and a ``fix`` bumps
  PATCH; other types do not trigger a release on their own;
- before 1.0.0 the public API is unstable, so every level shifts down one
  place: a breaking change bumps MINOR and a ``feat`` or ``fix`` bumps PATCH.

``render_release_notes`` renders Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries within a
group are sorted, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the text of a ``BREAKING CHANGE`` footer when one is present.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return bool(self.type)


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`.

    Raises :class:`ValueError` for an empty or whitespace-only message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type="", scope=None, subject=header)

    scope = (match["scope"] or "").strip() or None
    note = _breaking_footer(lines[1:])
    return Commit(
        type=match["type"].lower(),
        scope=scope,
        subject=match["subject"],
        breaking=bool(match["bang"]) or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer value, or ``None`` if absent.

    The value continues over following lines until the next footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match["value"].strip()]
        for continuation in body[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return the SemVer level ("major", "minor", "patch") the commits imply.

    Returns ``None`` when no commit warrants a release.  This is the level
    for a post-1.0 version; :func:`next_version` applies the 0.x shift.
    """
    level = -1
    for commit in _coerce(commits):
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = max(level, _LEVELS.index("minor"))
        elif commit.type == "fix":
            level = max(level, _LEVELS.index("patch"))
    return _LEVELS[level] if level >= 0 else None


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` for the given commits.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is preserved.  If no commit warrants a release, ``base`` is
    returned unchanged.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match[name]) for name in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level is None:
        return base.strip()
    if major == 0:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    else:
        patch += 1
    return f"{match['prefix']}{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit, section: str) -> str:
    if section == "breaking":
        text = commit.breaking_note or commit.subject
    else:
        text = commit.subject
    if section == "other" and commit.conventional:
        label = commit.type + (f"({commit.scope})" if commit.scope else "")
        return f"- **{label}:** {text}"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[str | Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one group; breaking commits are listed
    under Breaking Changes regardless of type.  Empty groups are omitted.
    """
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    heading = f"## {version}" + (f" - {date}" if date else "")
    lines = [heading]
    for key, title in _SECTIONS:
        if grouped[key]:
            lines += ["", f"### {title}", ""]
            lines += sorted(grouped[key])
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
