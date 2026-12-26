"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope, the
``!`` breaking marker, subject and any ``BREAKING CHANGE:`` footer.  Messages
whose header does not follow the convention are kept as non-conventional
commits so they still show up in the release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- for ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` ->
  patch;
- for ``0.y.z`` (pre-1.0): breaking change -> minor, ``feat``/``fix`` ->
  patch, so a project never leaves 0.x implicitly;
- when no commit is breaking, ``feat`` or ``fix`` the base is returned
  unchanged.

``render_release_notes`` produces Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes.  Empty groups are omitted and entries
within a group are sorted, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:(?P<note>(?: .*)?)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING[ -]CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    text of a ``BREAKING CHANGE:`` footer when one is present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit ``message`` into a :class:`Commit`.

    Raises :class:`ValueError` if the message is empty or whitespace only.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note or None,
    )


def next_version(base_version: str, commits: Iterable[Commit | str]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix;
    the result never carries the prefix.  Raises :class:`ValueError` for any
    other version format.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _parse_all(commits)
    breaking = any(commit.breaking for commit in parsed)
    feature = any(commit.type == "feat" for commit in parsed)
    fix = any(commit.type == "fix" for commit in parsed)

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


def render_release_notes(
    version: str, commits: Iterable[Commit | str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    The heading is ``## <version>`` or ``## <version> - <date>`` when
    ``date`` is given.  Breaking commits are listed only under Breaking
    Changes, using their footer note when present.
    """
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _parse_all(commits):
        if commit.breaking:
            text = commit.breaking_note or commit.subject
            groups["breaking"].append(_scoped(commit.scope, text))
        elif commit.type in ("feat", "fix"):
            groups[commit.type].append(_scoped(commit.scope, commit.subject))
        elif commit.conventional:
            scope = f"({commit.scope})" if commit.scope else ""
            groups["other"].append(f"{commit.type}{scope}: {commit.subject}")
        else:
            groups["other"].append(commit.subject)

    heading = f"## {version}" if date is None else f"## {version} - {date}"
    blocks = [heading]
    for key, title in _SECTIONS:
        if groups[key]:
            entries = "\n".join(f"- {entry}" for entry in sorted(groups[key]))
            blocks.append(f"### {title}\n\n{entries}")
    if len(blocks) == 1:
        blocks.append("No changes.")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for raw commit ``messages``."""
    commits = _parse_all(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits, date)


def _parse_all(commits: Iterable[Commit | str]) -> list[Commit]:
    return [
        commit if isinstance(commit, Commit) else parse_commit(commit)
        for commit in commits
    ]


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text from ``body`` lines.

    Continuation lines are joined with single spaces until a blank line or
    the next footer token.  Returns ``None`` when there is no such footer and
    ``""`` when the footer has no text.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            text = continuation.strip()
            if not text or _FOOTER_TOKEN_RE.match(text):
                break
            parts.append(text)
        return " ".join(part for part in parts if part)
    return None


def _scoped(scope: str | None, text: str) -> str:
    return f"**{scope}:** {text}" if scope else text
