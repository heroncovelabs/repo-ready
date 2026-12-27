"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` turns one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footers, subject).  Messages that
  do not follow the convention are kept with ``conventional=False``.
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a commit list.  Breaking
  changes bump the major version, except while the major version is ``0``
  (pre-1.0), where they bump the minor version instead.
- :func:`render_release_notes` renders grouped Markdown in the order
  breaking changes, features, fixes, other changes.
- :func:`build_changelog` combines the above into a single result.

Every function is pure and deterministic: the same inputs always produce the
same output, and no clock or environment is read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "ChangelogRelease",
    "parse_commit",
    "parse_commits",
    "bump_level",
    "next_version",
    "render_release_notes",
    "build_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]| #)(?P<value>.*)$"
)
_BASE_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

# Commit types that produce a release entry and their bump level.
_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix"})
_PATCH_TYPES = frozenset({"fix", "perf"})

_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased; ``scope`` is ``None`` when absent.  ``breaking``
    is true when the header has ``!`` or a ``BREAKING CHANGE`` footer exists;
    ``breaking_descriptions`` holds the footer values.  For non-conventional
    messages ``type`` and ``scope`` are ``None`` and ``subject`` is the first
    line of the message.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_descriptions: tuple[str, ...] = ()
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ChangelogRelease:
    """Result of :func:`build_changelog`."""

    previous_version: str
    version: str
    bump: str | None
    notes: str


def _split_footer(lines: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the header into body lines and footers.

    A footer starts at a ``Token: value`` or ``Token #value`` line that is
    the first line after the header, follows a blank line, or follows another
    footer.  Other non-blank lines continue the previous footer's value until
    the next blank line.
    Everything else is body text.
    """
    body: list[str] = []
    footers: list[tuple[str, str]] = []
    in_footer = False
    previous_blank = True  # the first line after the header counts as a start
    for line in lines:
        if line.strip() == "":
            in_footer = False
            previous_blank = True
            body.append(line)
            continue
        match = _FOOTER_RE.match(line)
        if match and (previous_blank or in_footer):
            in_footer = True
            footers.append((match.group("token"), match.group("value").strip()))
        elif in_footer:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
        else:
            body.append(line)
        previous_blank = False
    # Footer lines were not added to body; trim trailing blank lines there.
    while body and body[-1].strip() == "":
        body.pop()
    return body, footers


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.

    Raises :class:`ValueError` for a blank message.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("commit message must be a non-empty string")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].rstrip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header.strip(),
            breaking=False,
            body="\n".join(lines[1:]).strip("\n"),
        )

    body_lines, footers = _split_footer(lines[1:])
    breaking_descriptions = tuple(
        value for token, value in footers if token in _BREAKING_TOKENS
    )
    scope = match.group("scope")
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("breaking")) or bool(breaking_descriptions),
        breaking_descriptions=breaking_descriptions,
        body="\n".join(body_lines).strip("\n"),
        footers=tuple(footers),
    )


def parse_commits(messages: list[str] | tuple[str, ...]) -> list[ConventionalCommit]:
    """Parse several commit messages, preserving order."""
    return [parse_commit(message) for message in messages]


def _coerce_commits(commits) -> list[ConventionalCommit]:
    parsed = []
    for commit in commits:
        if isinstance(commit, ConventionalCommit):
            parsed.append(commit)
        else:
            parsed.append(parse_commit(commit))
    return parsed


def bump_level(base_version: str, commits) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None``.

    ``commits`` may be raw messages or :class:`ConventionalCommit` objects.
    Breaking changes give ``"major"`` when the base major version is at least
    1, and ``"minor"`` while it is ``0`` (pre-1.0).  Features give ``"minor"``
    and fixes or performance changes give ``"patch"``.  Non-conventional and
    other-typed commits do not trigger a release.
    """
    parsed = _coerce_commits(commits)
    base_major = _parse_base(base_version)[0]
    if any(c.breaking for c in parsed):
        return "major" if base_major >= 1 else "minor"
    if any(c.type in _FEATURE_TYPES for c in parsed if c.conventional):
        return "minor"
    if any(c.type in _PATCH_TYPES for c in parsed if c.conventional):
        return "patch"
    return None


def _parse_base(base_version: str) -> tuple[int, int, int]:
    match = _BASE_VERSION_RE.match(base_version.strip() if isinstance(base_version, str) else "")
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(base_version: str, commits) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version.

    When no commit warrants a release the base version is returned unchanged.
    Bumping a level resets the lower components to zero.
    """
    major, minor, patch = _parse_base(base_version)
    level = bump_level(base_version, commits)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


_SECTIONS = (
    ("BREAKING CHANGES", None),
    ("Features", _FEATURE_TYPES),
    ("Bug Fixes", _FIX_TYPES),
    ("Other Changes", None),
)


def _entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(version: str, commits, date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections, in order: ``BREAKING CHANGES``, ``Features``, ``Bug Fixes``,
    ``Other Changes``.  Each commit appears in exactly one section: breaking
    commits go under ``BREAKING CHANGES``; the rest by type (``feat``,
    ``fix``), and everything else, including non-conventional messages, under
    ``Other Changes``.  Commits keep their input order within a section and
    empty sections are omitted.
    """
    parsed = _coerce_commits(commits)
    breaking = [c for c in parsed if c.breaking]
    features = [c for c in parsed if not c.breaking and c.conventional and c.type in _FEATURE_TYPES]
    fixes = [c for c in parsed if not c.breaking and c.conventional and c.type in _FIX_TYPES]
    others = [
        c for c in parsed
        if not c.breaking and not (c.conventional and c.type in (_FEATURE_TYPES | _FIX_TYPES))
    ]
    groups = [breaking, features, fixes, others]

    header = f"## [{version}]" + (f" - {date}" if date else "")
    lines = [header, ""]
    for (title, _), group in zip(_SECTIONS, groups):
        if not group:
            continue
        lines.append(f"### {title}")
        lines.append("")
        for commit in group:
            lines.append(_entry(commit))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_changelog(base_version: str, commits, date: str | None = None) -> ChangelogRelease:
    """Compute the next version and its release notes in one call."""
    parsed = _coerce_commits(commits)
    version = next_version(base_version, parsed)
    return ChangelogRelease(
        previous_version=base_version,
        version=version,
        bump=bump_level(base_version, parsed),
        notes=render_release_notes(version, parsed, date=date),
    )
