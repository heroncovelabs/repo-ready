"""Keep-a-Changelog heading guard (variant d28a-152).

Pure standard library, no side effects. ``parse_changelog`` reads level-2
headings (``## [Unreleased]`` and ``## [X.Y.Z] - YYYY-MM-DD``, optionally
followed by ``[YANKED]``) outside fenced code blocks. Any other level-2
heading is an error (fail-closed). ``validate_changelog`` reports:

- ``missing_unreleased``: no Unreleased section.
- ``unreleased_not_first``: Unreleased is not the first section.
- ``duplicate_version``: a version appears more than once.
- ``order_violation``: a release is not strictly lower than the one above it
  (newest first is required).
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "ChangelogError",
    "Issue",
    "Report",
    "Section",
    "parse_changelog",
    "parse_version",
    "validate_changelog",
]

_VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_RELEASE_RE = re.compile(
    r"^## \[([^\]\s]+)\] - (\d{4}-\d{2}-\d{2})(?: \[YANKED\])?$"
)
_UNRELEASED_RE = re.compile(r"^## \[Unreleased\]$")
_FENCE_RE = re.compile(r"^\s{0,3}(```|~~~)")


class ChangelogError(ValueError):
    """Raised for invalid input or malformed changelog headings."""


@dataclass(frozen=True)
class Section:
    """A parsed section heading."""

    line: int
    version: Optional[tuple[int, int, int]]  # None for Unreleased
    date: Optional[str]


@dataclass(frozen=True)
class Issue:
    code: str
    line: int
    message: str


@dataclass(frozen=True)
class Report:
    sections: tuple[Section, ...]
    issues: tuple[Issue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def parse_version(text: str) -> tuple[int, int, int]:
    """Parse strict ``MAJOR.MINOR.PATCH`` (no prefix, no leading zeros)."""
    if not isinstance(text, str):
        raise ChangelogError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.match(text)
    if match is None:
        raise ChangelogError(f"invalid semantic version: {text!r}")
    major, minor, patch = (int(p) for p in match.groups())
    return major, minor, patch


def parse_changelog(text: str) -> tuple[Section, ...]:
    """Parse level-2 headings of a changelog, in document order."""
    if not isinstance(text, str):
        raise ChangelogError(f"changelog text must be a string, got {type(text).__name__}")
    sections: list[Section] = []
    fence: Optional[str] = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
            continue
        if fence is not None or not re.match(r"^##(?!#)", line):
            continue
        if _UNRELEASED_RE.match(line):
            sections.append(Section(number, None, None))
            continue
        match = _RELEASE_RE.match(line)
        if match is None:
            raise ChangelogError(f"line {number}: malformed section heading: {line!r}")
        try:
            version = parse_version(match.group(1))
        except ChangelogError as exc:
            raise ChangelogError(f"line {number}: {exc}") from None
        try:
            datetime.date.fromisoformat(match.group(2))
        except ValueError:
            raise ChangelogError(f"line {number}: invalid date: {match.group(2)!r}") from None
        sections.append(Section(number, version, match.group(2)))
    return tuple(sections)


def _fmt(version: tuple[int, int, int]) -> str:
    return ".".join(str(p) for p in version)


def validate_changelog(text: str) -> Report:
    """Parse and validate ``text``; issues are ordered by line then code."""
    sections = parse_changelog(text)
    issues: list[Issue] = []
    unreleased = [s for s in sections if s.version is None]
    if not unreleased:
        issues.append(Issue("missing_unreleased", 0, "no [Unreleased] section found"))
    else:
        if sections[0].version is not None:
            issues.append(
                Issue("unreleased_not_first", unreleased[0].line, "[Unreleased] must be the first section")
            )
        for extra in unreleased[1:]:
            issues.append(Issue("duplicate_version", extra.line, "duplicate version: Unreleased"))
    seen: set[tuple[int, int, int]] = set()
    previous: Optional[tuple[int, int, int]] = None
    for section in sections:
        version = section.version
        if version is None:
            continue
        if version in seen:
            issues.append(Issue("duplicate_version", section.line, f"duplicate version: {_fmt(version)}"))
        elif previous is not None and version > previous:
            issues.append(
                Issue(
                    "order_violation",
                    section.line,
                    f"version {_fmt(version)} is newer than preceding {_fmt(previous)}",
                )
            )
        seen.add(version)
        previous = version
    issues.sort(key=lambda i: (i.line, i.code))
    return Report(sections, tuple(issues))
