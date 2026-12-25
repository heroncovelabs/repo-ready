"""Conventional Commits parser and SemVer changelog / next-version builder.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a base version and a
commit list, ``render_release_notes`` renders grouped Markdown, and
``build_release`` does both at once.

Version rules (the highest applicable bump wins):

=====================  =========  =========
commits contain        >= 1.0.0   0.x
=====================  =========  =========
a breaking change      major      minor
a ``feat``             minor      minor
any other commit       patch      patch
no commits             unchanged  unchanged
=====================  =========  =========

A 0.x version is therefore never promoted to 1.0.0 automatically.  Commits that
do not follow Conventional Commits count as "other" commits.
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

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# A git-trailer style footer: ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::(?:[ \t]+|$)| #)"
    r"(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)
_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole header line.  ``scope`` is ``None``
    when absent or blank.  ``breaking`` is true for a ``!`` marker or a
    ``BREAKING CHANGE`` footer; ``breaking_description`` holds the footer text.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def group(self) -> str:
        """Return the release notes group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type == "fix":
            return "Fixes"
        return "Other Changes"


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message`` (header, body and footers).

    A header that is not ``type(scope)!: subject`` yields a commit whose
    ``type`` is ``None``; its ``BREAKING CHANGE`` footer is still honoured.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    header = lines[0].strip()
    footer = _breaking_footer(lines)
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(
            subject=header,
            breaking=footer is not None,
            breaking_description=footer,
        )
    return Commit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=match.group("bang") is not None or footer is not None,
        breaking_description=footer,
    )


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    See the module docstring for the bump rules.  A leading ``v`` and any
    pre-release or build metadata are accepted but dropped from the result.

    Raises ``ValueError`` for an invalid version or a blank message, and
    ``TypeError`` if ``commits`` is a single string or holds anything other
    than strings and :class:`Commit` values.
    """
    match = (
        _SEMVER_RE.fullmatch(base_version.strip())
        if isinstance(base_version, str)
        else None
    )
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {commit.group for commit in _parsed(commits)}
    if "Breaking Changes" in groups and major > 0:
        return f"{major + 1}.0.0"
    if "Breaking Changes" in groups or "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes,
    with empty groups omitted.  Each commit is listed once and keeps its input
    order within its group.  A ``BREAKING CHANGE`` description is nested under
    its commit.

    Raises ``ValueError`` for a blank version or message, and ``TypeError`` if
    ``commits`` is a single string or holds an unsupported item.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    grouped: dict[str, list[Commit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _parsed(commits):
        grouped[commit.group].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: Iterable[str | Commit]) -> tuple[str, str]:
    """Return ``(next version, release notes)`` for ``commits``.

    ``commits`` may be a one-shot iterable.  Errors are those of
    :func:`next_version`.
    """
    parsed = _parsed(commits)
    version = next_version(base_version, parsed)
    return version, render_release_notes(version, parsed)


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the ``BREAKING CHANGE`` footers, or ``None``.

    The footer section starts at the first footer line that follows a blank
    line; a footer value runs until the next footer line.
    """
    in_footers = False
    collecting = False
    values: list[str] = []
    for previous, line in zip(lines, lines[1:]):
        match = _FOOTER_RE.match(line.rstrip())
        if match and (in_footers or not previous.strip()):
            in_footers = True
            collecting = match.group("token") in _BREAKING_TOKENS
            if collecting:
                values.append(match.group("value"))
        elif collecting:
            values.append(line)
    return _one_line(" ".join(values)) or None


def _parsed(commits: Iterable[str | Commit]) -> list[Commit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of messages, not a single string")
    return [item if isinstance(item, Commit) else parse_commit(item) for item in commits]


def _render_commit(commit: Commit) -> list[str]:
    text = _one_line(commit.subject)
    if commit.scope:
        text = f"**{_one_line(commit.scope)}:** {text}"
    lines = [f"- {text}"]
    if commit.breaking_description:
        lines.append(f"  - {_one_line(commit.breaking_description)}")
    return lines


def _one_line(text: str) -> str:
    return " ".join(text.split())
