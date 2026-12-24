"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` reads one commit message into a :class:`ConventionalCommit`
(type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer and
subject).  Messages that do not follow the convention return ``None``.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base version
and a list of commit messages.  Non-conventional messages are ignored.

Pre-1.0 rules (``0.y.z``): a breaking change or a ``feat`` bumps the minor
version and resets the patch version, any other change bumps the patch.  A
breaking change never moves ``0.y.z`` to ``1.0.0`` automatically.

``render_release_notes`` renders grouped Markdown release notes in the order
Breaking Changes, Features, Fixes, Other Changes.  The output depends only on
its inputs (no clock is read), so the same input always renders the same text.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "GROUP_TITLES",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

# ``type(scope)!: description`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<note>.*)$")
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Display order of the release-note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed Conventional Commit.

    ``type`` is lower-cased, ``scope`` is ``None`` when absent or blank, and
    ``breaking`` is true for a ``!`` marker or a ``BREAKING CHANGE`` footer.
    ``breaking_note`` holds the footer text (``None`` when there is no footer).
    """

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def group(self) -> str:
        """Return the release-note group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type == "fix":
            return "Fixes"
        return "Other Changes"


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse one commit ``message``; return ``None`` if it is not conventional.

    Only the subject line and the footers are read.  A ``BREAKING CHANGE:`` or
    ``BREAKING-CHANGE:`` footer marks the commit as breaking; indented lines
    directly after the footer continue its text.  Raises ``TypeError`` if
    ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.replace("\r\n", "\n").strip().split("\n")
    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None

    breaking_note: str | None = None
    continuing = False
    for line in lines[1:]:
        footer = _FOOTER_RE.match(line.strip())
        if footer is not None:
            breaking_note = footer.group("note").strip()
            continuing = True
        elif continuing and line[:1] in (" ", "\t") and line.strip():
            breaking_note = f"{breaking_note} {line.strip()}".strip()
        else:
            continuing = False

    scope = (match.group("scope") or "").strip() or None
    return ConventionalCommit(
        type=match.group("type").lower(),
        description=match.group("description").strip(),
        scope=scope,
        breaking=match.group("bang") is not None or breaking_note is not None,
        breaking_note=breaking_note,
    )


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` after ``base_version``.

    For ``1.y.z`` and later, a breaking change bumps the major version, a
    ``feat`` bumps the minor version, and any other change bumps the patch
    version.  For ``0.y.z`` a breaking change or a ``feat`` bumps the minor
    version and any other change bumps the patch version, so the result never
    reaches ``1.0.0``.  Non-conventional messages are ignored, and with no
    relevant commits the base version is returned unchanged.  A leading ``v``
    and any pre-release or build metadata are accepted and dropped.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` if ``messages`` is a string or contains a non-string.
    """
    major, minor, patch = _parse_semver(base_version)
    commits = _parse_all(messages)
    if not commits:
        return f"{major}.{minor}.{patch}"

    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type == "feat" for commit in commits)
    if major == 0:
        if breaking or feature:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if breaking:
        return f"{major + 1}.0.0"
    if feature:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(
    version: str, messages: Iterable[str], release_date: str | None = None
) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``.

    The heading is ``## [version]``, followed by `` - YYYY-MM-DD`` when
    ``release_date`` is given.  Entries are grouped under Breaking Changes,
    Features, Fixes and Other Changes (in that order, empty groups omitted) and
    keep their input order within a group.  Non-conventional messages are
    ignored.  Raises ``ValueError`` for a blank version or an invalid
    ``release_date``, and ``TypeError`` for bad ``messages``.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    heading = f"## [{version.strip()}]"
    if release_date is not None:
        if not isinstance(release_date, str) or not _DATE_RE.match(release_date.strip()):
            raise ValueError(f"not an ISO date (YYYY-MM-DD): {release_date!r}")
        try:
            date = datetime.date.fromisoformat(release_date.strip())
        except ValueError:
            raise ValueError(f"not an ISO date (YYYY-MM-DD): {release_date!r}") from None
        heading += f" - {date.isoformat()}"

    commits = _parse_all(messages)
    grouped: dict[str, list[ConventionalCommit]] = {title: [] for title in GROUP_TITLES}
    for commit in commits:
        grouped[commit.group].append(commit)

    lines = [heading, ""]
    if not commits:
        lines += ["_No notable changes._", ""]
    for title in GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines.append(_render_entry(commit))
            if commit.breaking and commit.breaking_note:
                lines.append(f"  - {commit.breaking_note}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _render_entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.description}"
    return f"- {commit.description}"


def _parse_all(messages: Iterable[str]) -> list[ConventionalCommit]:
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of strings, not a string")
    commits: list[ConventionalCommit] = []
    for message in messages:
        commit = parse_commit(message)
        if commit is not None:
            commits.append(commit)
    return commits


def _parse_semver(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))
