"""Conventional Commits parsing and deterministic SemVer release building.

- :func:`parse_commit` splits a commit message into type, scope, breaking
  marker, subject and ``BREAKING CHANGE`` footer.  Messages that do not follow
  the Conventional Commits header format are returned with
  ``conventional=False`` instead of raising.
- :func:`bump_level` and :func:`next_version` derive the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a list of commits.

  * Breaking change  -> major bump; for pre-1.0 bases (``0.y.z``) -> minor bump.
  * ``feat``         -> minor bump; for pre-1.0 bases -> patch bump.
  * ``fix`` / ``perf`` -> patch bump.
  * anything else    -> no release (``None``).

- :func:`render_release_notes` renders Markdown release notes grouped as
  *Breaking Changes*, *Features*, *Fixes* and *Other Changes*, in that order.
  Output depends only on its inputs (no clock access unless asked for).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

__all__ = [
    "ParsedCommit",
    "SemVer",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "group_commits",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_GROUP_BREAKING = "Breaking Changes"
_GROUP_FEATURES = "Features"
_GROUP_FIXES = "Fixes"
_GROUP_OTHER = "Other Changes"
_GROUP_ORDER = (_GROUP_BREAKING, _GROUP_FEATURES, _GROUP_FIXES, _GROUP_OTHER)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` is lower-cased; ``scope`` is ``None`` when absent.  For
    non-conventional messages ``type`` and ``scope`` are ``None`` and
    ``subject`` is the first line of the message.
    """

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    body: str
    breaking: bool
    breaking_description: Optional[str]


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message according to the Conventional Commits spec."""
    text = message.replace("\r\n", "\n").strip("\n").strip()
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    body_lines = list(rest)
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    body = "\n".join(line.rstrip() for line in body_lines).strip()

    breaking_description: Optional[str] = None
    for line in rest:
        match = _BREAKING_FOOTER_RE.match(line.rstrip())
        if match:
            breaking_description = match.group("text").strip()
            break
    breaking_footer = breaking_description is not None

    header_match = _HEADER_RE.match(header)
    if header_match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            body=body,
            breaking=breaking_footer,
            breaking_description=breaking_description,
        )

    scope = header_match.group("scope")
    scope = scope.strip() if scope is not None else None
    if scope == "":
        scope = None
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=header_match.group("type").lower(),
        scope=scope,
        subject=header_match.group("subject").strip(),
        body=body,
        breaking=bool(header_match.group("bang")) or breaking_footer,
        breaking_description=breaking_description,
    )


def parse_version(version: str) -> SemVer:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``).

    Pre-release and build metadata are rejected with :class:`ValueError`.
    """
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return SemVer(int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def bump_level(commits: Iterable[ParsedCommit], base: SemVer) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    Pre-1.0 bases (``major == 0``) follow the 0.x convention: breaking changes
    bump the minor version and features bump the patch version.
    """
    commits = list(commits)
    pre_1_0 = base.major == 0
    if any(c.breaking for c in commits):
        return "minor" if pre_1_0 else "major"
    if any(c.conventional and c.type == "feat" for c in commits):
        return "patch" if pre_1_0 else "minor"
    if any(c.conventional and c.type in ("fix", "perf") for c in commits):
        return "patch"
    return None


def next_version(base: str | SemVer, commits: Iterable[ParsedCommit]) -> str:
    """Return the next version string; unchanged ``base`` when nothing is releasable."""
    base_v = parse_version(base) if isinstance(base, str) else base
    level = bump_level(commits, base_v)
    if level == "major":
        new = SemVer(base_v.major + 1, 0, 0)
    elif level == "minor":
        new = SemVer(base_v.major, base_v.minor + 1, 0)
    elif level == "patch":
        new = SemVer(base_v.major, base_v.minor, base_v.patch + 1)
    else:
        new = base_v
    return str(new)


def _group_for(commit: ParsedCommit) -> str:
    if commit.breaking:
        return _GROUP_BREAKING
    if commit.conventional and commit.type == "feat":
        return _GROUP_FEATURES
    if commit.conventional and commit.type == "fix":
        return _GROUP_FIXES
    return _GROUP_OTHER


def group_commits(commits: Iterable[ParsedCommit]) -> Tuple[Tuple[str, Tuple[ParsedCommit, ...]], ...]:
    """Group commits into the release-note sections, in fixed order.

    A breaking commit is listed under *Breaking Changes* only.  Empty groups
    are omitted.  Commits keep their input order within each group.
    """
    buckets: dict[str, list[ParsedCommit]] = {name: [] for name in _GROUP_ORDER}
    for commit in commits:
        buckets[_group_for(commit)].append(commit)
    return tuple((name, tuple(buckets[name])) for name in _GROUP_ORDER if buckets[name])


def _entry(commit: ParsedCommit) -> str:
    if commit.conventional:
        prefix = f"**{commit.scope}**: " if commit.scope else ""
        line = f"- {prefix}{commit.subject}"
    else:
        line = f"- {commit.subject}"
    if commit.breaking and commit.breaking_description:
        line += f" ({commit.breaking_description})"
    return line


def render_release_notes(
    version: str,
    commits: Sequence[ParsedCommit],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    The heading is ``## [version] - date`` (the date part is omitted when
    ``date`` is ``None``).  Sections appear in the order Breaking Changes,
    Features, Fixes, Other Changes; empty sections are skipped.
    """
    heading = f"## [{version}]" + (f" - {date}" if date else "")
    lines = [heading]
    for name, members in group_commits(commits):
        lines.append("")
        lines.append(f"### {name}")
        lines.append("")
        lines.extend(_entry(c) for c in members)
    return "\n".join(lines) + "\n"
