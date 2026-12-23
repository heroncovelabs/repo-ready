"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message (header, body and footers) into a
:class:`Commit`, ``compute_next_version`` derives the next semantic version from
a base version and a commit list, ``render_release_notes`` renders grouped
Markdown, and ``build_release`` combines the last two.

Version rules, applying the highest one that matches:

* a breaking change bumps major, or minor while the major version is ``0``;
* a ``feat`` commit bumps minor (also while the major version is ``0``);
* any other commit, including a non-conventional one, bumps patch;
* an empty commit list leaves the version unchanged.

A ``0.x`` version is never promoted to ``1.0.0`` automatically.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# A footer is ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(
    r"(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::(?:[ \t]+|$)| #)"
    r"(?P<value>.*)"
)
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})

# Display order of the release note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional commit, whose
    ``subject`` is then the whole header line.  ``scope`` is ``None`` when absent
    or blank.  ``breaking`` is true for a ``!`` marker or a ``BREAKING CHANGE``
    footer, and ``breaking_description`` holds the footer text, if any.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        """Return whether the header follows Conventional Commits."""
        return self.type is not None

    @property
    def group(self) -> str:
        """Return the release note group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type in _FEATURE_TYPES:
            return "Features"
        if self.type in _FIX_TYPES:
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Release:
    """The next version and its rendered Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message``.

    Leading blank lines are ignored.  A ``BREAKING CHANGE`` (or
    ``BREAKING-CHANGE``) footer is honoured only in the footer section, which
    starts at a footer line preceded by a blank line.  It marks the commit as
    breaking even if the header is non-conventional.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if it
    is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    header = lines[0].strip()
    breaking, description = _breaking_footer(lines)
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return Commit(None, header, breaking=breaking, breaking_description=description)
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=breaking or match.group("bang") is not None,
        breaking_description=description,
    )


def compute_next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    See the module docstring for the bump rules.  A leading ``v``, surrounding
    whitespace and any pre-release or build metadata are accepted but dropped
    from the result.

    Raises ``ValueError`` if ``base_version`` is not a semantic version or a
    message is blank, and ``TypeError`` for a commit of the wrong type.
    """
    match = (
        _SEMVER_RE.fullmatch(base_version.strip()) if isinstance(base_version, str) else None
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
    empty groups are omitted, and commits keep their input order in a group.

    Raises ``ValueError`` for a blank version or message, and ``TypeError`` for
    a commit of the wrong type.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    grouped: dict[str, list[Commit]] = {title: [] for title in GROUP_TITLES}
    for commit in _parsed(commits):
        grouped[commit.group].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: Iterable[str | Commit]) -> Release:
    """Compute the next version and render its release notes.

    Raises the same errors as :func:`compute_next_version`.
    """
    parsed = _parsed(commits)
    version = compute_next_version(base_version, parsed)
    return Release(version, render_release_notes(version, parsed))


def _breaking_footer(lines: list[str]) -> tuple[bool, str | None]:
    in_footers = False
    collecting = False
    breaking = False
    description: list[str] = []
    for index in range(1, len(lines)):
        line = lines[index]
        match = _FOOTER_RE.fullmatch(line)
        if match is not None and (in_footers or not lines[index - 1].strip()):
            in_footers = True
            collecting = match.group("token") in _BREAKING_TOKENS
            if collecting:
                breaking = True
                description.append(match.group("value"))
        elif collecting:
            description.append(line)
    return breaking, _one_line(" ".join(description)) or None


def _parsed(commits: Iterable[str | Commit]) -> list[Commit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a single str")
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
