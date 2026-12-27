"""Conventional Commits parsing and deterministic SemVer release builder.

- :func:`parse_commit` parses one commit message (``type(scope)!: subject``
  header plus optional ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers)
  into a :class:`Commit`.  Messages that do not follow the convention are
  kept as non-conventional commits instead of being dropped.
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list.  Versions ``>= 1.0.0`` follow the usual rules (breaking ->
  major, ``feat`` -> minor, anything else -> patch).  Pre-1.0 versions
  (``0.y.z``) use the common initial-development convention: breaking changes
  bump the minor version and everything else bumps the patch version.
- :func:`render_release_notes` renders Markdown release notes grouped as
  Breaking Changes, Features, Fixes and Other Changes, in that order.

Everything is pure and deterministic: the same inputs always produce the same
output, and entries keep their input order inside each group.
"""

from __future__ import annotations

import datetime as _datetime
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "BREAKING_GROUP",
    "FEATURE_GROUP",
    "FIX_GROUP",
    "OTHER_GROUP",
    "GROUP_ORDER",
    "Commit",
    "parse_commit",
    "parse_commits",
    "parse_semver",
    "next_version",
    "render_release_notes",
    "build_release",
]

BREAKING_GROUP = "Breaking Changes"
FEATURE_GROUP = "Features"
FIX_GROUP = "Fixes"
OTHER_GROUP = "Other Changes"
GROUP_ORDER = (BREAKING_GROUP, FEATURE_GROUP, FIX_GROUP, OTHER_GROUP)

_FIX_TYPES = frozenset({"fix", "perf"})

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/en/v1.0.0/
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]?(?P<note>.*)$")
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages.
    ``scope`` is ``None`` when absent or blank.  ``breaking`` is true when the
    header has a ``!`` marker or a ``BREAKING CHANGE:`` footer is present;
    ``breaking_note`` holds the footer text (or ``None``).
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True

    @property
    def group(self) -> str:
        """Return the release-notes group this commit belongs to."""
        if self.breaking:
            return BREAKING_GROUP
        if self.type == "feat":
            return FEATURE_GROUP
        if self.type in _FIX_TYPES:
            return FIX_GROUP
        return OTHER_GROUP


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message`` (subject line plus optional body/footers).

    Raises ``TypeError`` for non-string input and ``ValueError`` for a blank
    message.  A message whose first line does not match the Conventional Commits
    header is returned with ``conventional=False`` and ``type=None``.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a str, got {type(message).__name__}")
    lines = [line.rstrip() for line in message.replace("\r\n", "\n").split("\n")]
    header = lines[0].strip() if lines else ""
    if not header:
        raise ValueError("commit message is blank")

    breaking_note: str | None = None
    breaking = False
    for line in lines[1:]:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            breaking = True
            breaking_note = footer.group("note").strip() or None
            break

    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(
            type=None,
            subject=header,
            breaking=breaking,
            breaking_note=breaking_note,
            conventional=False,
        )
    scope = (match.group("scope") or "").strip() or None
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=scope,
        breaking=breaking or match.group("bang") is not None,
        breaking_note=breaking_note,
        conventional=True,
    )


def parse_commits(messages: Sequence[str]) -> list[Commit]:
    """Parse every message in ``messages`` with :func:`parse_commit`, keeping order."""
    return [parse_commit(message) for message in messages]


def parse_semver(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for a ``MAJOR.MINOR.PATCH`` version.

    A leading ``v`` and pre-release/build metadata are accepted and dropped.
    Raises ``ValueError`` for anything else.
    """
    match = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    Rules, with the highest applicable bump winning:

    - ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, otherwise patch.
    - ``0.y.z``: breaking -> minor (``0.(y+1).0``), otherwise patch
      (``0.y.(z+1)``); features do not bump the minor version pre-1.0.

    With no commits the base version is returned unchanged (metadata dropped).
    Raises ``TypeError`` if an item is not a :class:`Commit`.
    """
    major, minor, patch = parse_semver(base_version)
    checked = _checked(commits)
    if not checked:
        return f"{major}.{minor}.{patch}"

    any_breaking = any(commit.breaking for commit in checked)
    any_feature = any(commit.type == "feat" for commit in checked)
    if major == 0:
        if any_breaking:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if any_breaking:
        return f"{major + 1}.0.0"
    if any_feature:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(version: str, date_iso: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version`` released on ``date_iso``.

    Output is ``## [version] - YYYY-MM-DD`` followed by one ``### Group``
    section per non-empty group, in :data:`GROUP_ORDER`.  Each commit appears
    once, in the group returned by :attr:`Commit.group`, in input order.
    Raises ``ValueError`` for a blank version or a date that is not a real
    ISO ``YYYY-MM-DD`` date, and ``TypeError`` for non-:class:`Commit` items.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    if not isinstance(date_iso, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_iso.strip()):
        raise ValueError(f"not an ISO date (YYYY-MM-DD): {date_iso!r}")
    try:
        date = _datetime.date.fromisoformat(date_iso.strip())
    except ValueError:
        raise ValueError(f"not an ISO date (YYYY-MM-DD): {date_iso!r}") from None

    grouped: dict[str, list[Commit]] = {title: [] for title in GROUP_ORDER}
    for commit in _checked(commits):
        grouped[commit.group].append(commit)

    lines = [f"## [{_one_line(version)}] - {date.isoformat()}", ""]
    if not any(grouped.values()):
        lines.append("_No changes._")
        lines.append("")
    for title in GROUP_ORDER:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines.append(_render_bullet(commit))
            if commit.breaking and commit.breaking_note:
                lines.append(f"  - BREAKING CHANGE: {_one_line(commit.breaking_note)}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(
    base_version: str, date_iso: str, messages: Sequence[str]
) -> tuple[str, str]:
    """Parse commit ``messages`` and return ``(next_version, release_notes_markdown)``."""
    commits = parse_commits(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, date_iso, commits)


def _checked(commits: Iterable[Commit]) -> list[Commit]:
    checked = list(commits)
    for commit in checked:
        if not isinstance(commit, Commit):
            raise TypeError(f"expected Commit, got {type(commit).__name__}")
    return checked


def _render_bullet(commit: Commit) -> str:
    subject = _one_line(commit.subject)
    if commit.scope:
        return f"- **{_one_line(commit.scope)}:** {subject}"
    return f"- {subject}"


def _one_line(text: str) -> str:
    return " ".join(text.split())
