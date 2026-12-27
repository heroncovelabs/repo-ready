"""Conventional Commits parsing and deterministic SemVer release builder.

``parse_commit`` splits one commit message into its Conventional Commits
parts: ``type``, optional ``scope``, the ``!`` breaking marker, the
``subject``, and footers (including ``BREAKING CHANGE`` footers).  Messages
that do not follow the convention are returned with ``conventional=False``
and are never treated as breaking.

``next_version`` computes the next SemVer version from a base version and a
commit list:

- any breaking change (``!`` marker or ``BREAKING CHANGE`` footer) is a major
  bump, except while the major version is ``0``;
- ``feat`` is a minor bump, ``fix`` is a patch bump;
- other types and non-conventional commits do not bump the version.

Pre-1.0 rules (major version ``0``): a breaking change bumps the minor
version and resets the patch version (``0.4.2 -> 0.5.0``), while features
and fixes bump the patch version (``0.4.2 -> 0.4.3``).

``render_release_notes`` produces Keep-a-Changelog style Markdown grouped as
Breaking Changes, Features, Bug Fixes and Other Changes.  Commits keep their
input order inside each group, and empty groups are omitted, so the output
is a pure function of its inputs.  A breaking commit appears only in the
Breaking Changes group.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "BUMP_MAJOR",
    "BUMP_MINOR",
    "BUMP_PATCH",
    "BUMP_NONE",
    "ConventionalCommit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

BUMP_MAJOR = "major"
BUMP_MINOR = "minor"
BUMP_PATCH = "patch"
BUMP_NONE = "none"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?:: | #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_TITLES = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """The parsed parts of one commit message."""

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Release:
    """A computed release: the bump applied, the new version and its notes."""

    base_version: str
    bump: str
    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message following the Conventional Commits spec.

    Non-conventional messages keep their first line as ``subject`` and have
    ``type`` set to ``None``.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
        )

    body_lines = lines[1:]
    body_parts: list[str] = []
    footers: list[tuple[str, str]] = []
    in_footers = False
    # A footer must follow a blank line; the header's own line end counts as
    # the separator for the first line after it.
    after_blank = True
    for line in body_lines:
        if not line.strip():
            after_blank = True
            if not in_footers:
                body_parts.append("")
            continue
        footer = _FOOTER_RE.match(line)
        if footer and (after_blank or in_footers):
            in_footers = True
            footers.append((footer.group("token"), footer.group("value").strip()))
        elif in_footers:
            # Continuation line of the previous footer value.
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
        else:
            body_parts.append(line)
        after_blank = False

    breaking_description: str | None = None
    for token, value in footers:
        if token.replace("-", " ") == "BREAKING CHANGE":
            breaking_description = value
            break

    breaking = bool(match.group("bang")) or breaking_description is not None
    while body_parts and not body_parts[-1].strip():
        body_parts.pop()

    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_description=breaking_description,
        body="\n".join(body_parts).strip("\n"),
        footers=tuple(footers),
    )


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _bump_kind(commits: list[ConventionalCommit]) -> str:
    kinds = set()
    for commit in commits:
        if commit.breaking:
            kinds.add(BUMP_MAJOR)
        elif commit.conventional and commit.type == "feat":
            kinds.add(BUMP_MINOR)
        elif commit.conventional and commit.type == "fix":
            kinds.add(BUMP_PATCH)
    for kind in (BUMP_MAJOR, BUMP_MINOR, BUMP_PATCH):
        if kind in kinds:
            return kind
    return BUMP_NONE


def _effective_bump(base: tuple[int, int, int], bump: str) -> str:
    """Map a commit-level bump onto the bump applied to ``base``.

    Pre-1.0 (major ``0``): a breaking change becomes a minor bump, and
    features and fixes become patch bumps.
    """
    if base[0] == 0:
        if bump == BUMP_MAJOR:
            return BUMP_MINOR
        if bump == BUMP_MINOR:
            return BUMP_PATCH
    return bump


def _apply_bump(base: tuple[int, int, int], bump: str) -> tuple[int, int, int]:
    major, minor, patch = base
    if bump == BUMP_MAJOR:
        return major + 1, 0, 0
    if bump == BUMP_MINOR:
        return major, minor + 1, 0
    if bump == BUMP_PATCH:
        return major, minor, patch + 1
    return base


def _format(version: tuple[int, int, int]) -> str:
    return "{}.{}.{}".format(*version)


def _bump_for_version(base: tuple[int, int, int], bump: str) -> str:
    """Apply a commit-level ``bump`` to ``base`` and format the result."""
    return _format(_apply_bump(base, _effective_bump(base, bump)))


def next_version(base_version: str, commits: list[str] | list[ConventionalCommit]) -> str:
    """Return the next version for ``base_version`` given the commit messages.

    ``commits`` may be raw messages or already parsed
    :class:`ConventionalCommit` objects.  When nothing releasable is present
    the base version is returned unchanged.
    """
    base = _parse_version(base_version)
    parsed = _normalize(commits)
    return _bump_for_version(base, _bump_kind(parsed))


def _normalize(commits: list[str] | list[ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _entry(commit: ConventionalCommit) -> list[str]:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {prefix}{commit.subject}"]
    if commit.breaking and commit.breaking_description:
        lines.append(f"  - {commit.breaking_description}")
    return lines


def render_release_notes(version: str, commits: list[str] | list[ConventionalCommit]) -> str:
    """Render Markdown release notes for ``version`` from the commit list."""
    parsed = _normalize(commits)
    groups: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTION_TITLES}
    for commit in parsed:
        groups[_section_key(commit)].append(commit)

    out = [f"## [{version}]", ""]
    for key, title in _SECTION_TITLES:
        if not groups[key]:
            continue
        out.append(f"### {title}")
        out.append("")
        for commit in groups[key]:
            out.extend(_entry(commit))
        out.append("")
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out) + "\n"


def build_release(base_version: str, commits: list[str] | list[ConventionalCommit]) -> Release:
    """Compute the bump, next version and release notes in one call."""
    base = _parse_version(base_version)
    parsed = _normalize(commits)
    kind = _bump_kind(parsed)
    bump = _effective_bump(base, kind)
    version = _bump_for_version(base, kind)
    return Release(
        base_version=_format(base),
        bump=bump,
        version=version,
        notes=render_release_notes(version, parsed),
    )
