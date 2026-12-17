"""Deterministic release notes from Conventional Commit subjects.

``parse_conventional_commits`` turns commit subject lines (for example the
output of ``git log --format=%s``) into :class:`CommitEntry` values,
``suggest_next_version`` derives the next semantic version from them, and
``render_changelog_section`` renders a Markdown changelog section grouped into
Breaking Changes, Features, Fixes, and Chores.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# ``type(scope)!: description`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<description>\S.*)$"
)
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

FEATURE_TYPES = frozenset({"feat"})
FIX_TYPES = frozenset({"fix", "perf"})

# Display order of the changelog groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Chores")


@dataclass(frozen=True)
class CommitEntry:
    """One parsed Conventional Commit subject.

    ``type`` is lower-cased, ``scope`` is ``None`` when absent or blank, and
    ``breaking`` is true when the header carries a ``!`` marker.
    """

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    @property
    def group(self) -> str:
        """Return the changelog group title this entry belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type in FEATURE_TYPES:
            return "Features"
        if self.type in FIX_TYPES:
            return "Fixes"
        return "Chores"


def parse_conventional_commits(lines: Sequence[str]) -> list[CommitEntry]:
    """Parse Conventional Commit subject ``lines`` into entries, in input order.

    Only the first line of each item is considered.  Items that are not
    strings or do not match ``type(scope)!: description`` are skipped rather
    than raising, so arbitrary ``git log`` output can be passed in directly.
    """
    entries: list[CommitEntry] = []
    for line in lines:
        if not isinstance(line, str):
            continue
        header = (line.strip().splitlines() or [""])[0].strip()
        match = _HEADER_RE.match(header)
        if match is None:
            continue
        scope = (match.group("scope") or "").strip() or None
        entries.append(
            CommitEntry(
                type=match.group("type").lower(),
                description=match.group("description").strip(),
                scope=scope,
                breaking=match.group("bang") is not None,
            )
        )
    return entries


def suggest_next_version(current_semver: str, entries: Iterable[CommitEntry]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``current_semver``.

    Any breaking entry bumps the major version, otherwise any feature bumps
    the minor version, and any other entry bumps the patch version.  With no
    entries the current version is returned unchanged.  A leading ``v`` and
    any pre-release or build metadata are accepted but dropped from the
    result.

    Raises ``ValueError`` if ``current_semver`` is not a semantic version and
    ``TypeError`` if an entry is not a :class:`CommitEntry`.
    """
    match = _SEMVER_RE.match(current_semver.strip()) if isinstance(current_semver, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {current_semver!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {entry.group for entry in _checked(entries)}
    if "Breaking Changes" in groups:
        return f"{major + 1}.0.0"
    if "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_changelog_section(version: str, date_iso: str, entries: Iterable[CommitEntry]) -> str:
    """Render a Markdown changelog section for ``version`` released on ``date_iso``.

    Entries are grouped under Breaking Changes, Features, Fixes, and Chores
    (in that order, empty groups omitted) and keep their input order within a
    group.  Raises ``ValueError`` for a blank version or a date that is not
    ``YYYY-MM-DD``, and ``TypeError`` if an entry is not a :class:`CommitEntry`.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    if not isinstance(date_iso, str) or not _DATE_RE.match(date_iso.strip()):
        raise ValueError(f"not an ISO date (YYYY-MM-DD): {date_iso!r}")
    try:
        date = datetime.date.fromisoformat(date_iso.strip())
    except ValueError:
        raise ValueError(f"not an ISO date (YYYY-MM-DD): {date_iso!r}") from None

    grouped: dict[str, list[CommitEntry]] = {title: [] for title in GROUP_TITLES}
    for entry in _checked(entries):
        grouped[entry.group].append(entry)

    lines = [f"## [{_one_line(version)}] - {date.isoformat()}", ""]
    if not any(grouped.values()):
        lines += ["_No notable changes._"]
    for title in GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        lines += [_render_entry(entry) for entry in grouped[title]]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _checked(entries: Iterable[CommitEntry]) -> list[CommitEntry]:
    checked = list(entries)
    for entry in checked:
        if not isinstance(entry, CommitEntry):
            raise TypeError(f"expected CommitEntry, got {type(entry).__name__}")
    return checked


def _render_entry(entry: CommitEntry) -> str:
    description = _one_line(entry.description)
    if entry.scope:
        return f"- **{_one_line(entry.scope)}:** {description}"
    return f"- {description}"


def _one_line(text: str) -> str:
    return " ".join(text.split())
