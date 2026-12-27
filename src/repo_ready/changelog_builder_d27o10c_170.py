"""Conventional Commits parsing and deterministic SemVer release building.

- :func:`parse_commit` turns one commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footers,
  subject).  Messages that do not follow the convention are returned with
  ``conventional=False`` and never produce a version bump.
- :func:`determine_bump` and :func:`next_version` compute the next SemVer
  version from a base ``MAJOR.MINOR.PATCH`` version and a commit list.

  * Major ``>= 1``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch.
  * Major ``0`` (pre-1.0, initial development): breaking -> minor, and
    ``feat``/``fix`` -> patch.  A ``0.x`` project never bumps to ``1.0.0``
    implicitly.
  * When no commit is release-worthy the base version is returned unchanged.

- :func:`render_release_notes` renders grouped Markdown notes in the order
  *Breaking changes*, *Features*, *Fixes*, *Other changes*.  Output depends
  only on its inputs (commit order is preserved within each group).
- :func:`build_release` combines the two into a :class:`Release`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "Release",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]+|$)|[ \t]#)(?P<value>.*)$"
)
_SEMVER_CORE_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased; ``None`` for non-conventional messages, in which
    case ``subject`` is the first line of the message.  ``breaking`` is true
    when the header has ``!`` or a ``BREAKING CHANGE`` footer exists.
    ``breaking_descriptions`` holds the text of each ``BREAKING CHANGE`` footer.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    body: str
    footers: tuple[tuple[str, str], ...] = ()
    breaking_bang: bool = False
    breaking_descriptions: tuple[str, ...] = field(default_factory=tuple)

    @property
    def breaking(self) -> bool:
        return self.breaking_bang or bool(self.breaking_descriptions)


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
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
            body="\n".join(lines[1:]).strip("\n"),
        )

    rest = lines[1:]
    # Split the remainder into blank-line separated paragraphs.  Trailing
    # paragraphs whose first line is a footer token form the footer block;
    # everything before them is the body.
    paragraphs: list[list[str]] = []
    current: list[str] | None = None
    for line in rest:
        if line.strip() == "":
            current = None
            continue
        if current is None:
            current = []
            paragraphs.append(current)
        current.append(line)
    footer_index = len(paragraphs)
    for index in range(len(paragraphs) - 1, -1, -1):
        if _FOOTER_RE.match(paragraphs[index][0]):
            footer_index = index
        else:
            break
    body = "\n\n".join("\n".join(block) for block in paragraphs[:footer_index])
    footer_lines = [line for block in paragraphs[footer_index:] for line in block]
    footers: list[tuple[str, str]] = []
    for line in footer_lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            footers.append((footer.group("token"), footer.group("value").strip()))
        elif footers:
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + line.strip()).strip())

    breaking_descriptions = tuple(
        value for token, value in footers if token in _BREAKING_TOKENS
    )
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        body=body,
        footers=tuple(footers),
        breaking_bang=match.group("bang") is not None,
        breaking_descriptions=breaking_descriptions,
    )


@dataclass(frozen=True)
class Release:
    """Result of :func:`build_release`.

    ``bump`` is the SemVer component that changed (``major``/``minor``/
    ``patch``), or ``None`` when no commit warrants a release.
    """

    base_version: str
    next_version: str
    bump: str | None
    notes: str


def _parse_base(version: str) -> tuple[int, int, int]:
    match = _SEMVER_CORE_RE.match(version.strip())
    if match is None:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def determine_bump(commits: list[ConventionalCommit] | tuple[ConventionalCommit, ...]) -> str | None:
    """Return the strongest bump level (``major``/``minor``/``patch``) or ``None``.

    The level is independent of the base version; :func:`next_version` applies
    the pre-1.0 mapping.  Non-conventional commits never cause a bump.
    """
    level: str | None = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def _resolve(base_version: str, commits) -> tuple[str, str | None]:
    """Return ``(next_version, applied_bump)`` where ``applied_bump`` names the
    SemVer component that actually changed (``None`` when nothing changes)."""
    major, minor, patch = _parse_base(base_version)
    level = determine_bump(commits)
    if level is None:
        return f"{major}.{minor}.{patch}", None
    if major == 0:
        # Pre-1.0: breaking changes move the minor version; features and fixes
        # move the patch version.  Major stays 0 until maintainers choose 1.0.0.
        if level == "major":
            return f"0.{minor + 1}.0", "minor"
        return f"0.{minor}.{patch + 1}", "patch"
    if level == "major":
        return f"{major + 1}.0.0", "major"
    if level == "minor":
        return f"{major}.{minor + 1}.0", "minor"
    return f"{major}.{minor}.{patch + 1}", "patch"


def next_version(base_version: str, commits: list[ConventionalCommit] | tuple[ConventionalCommit, ...]) -> str:
    """Compute the next version string (no leading ``v``) for ``commits``.

    Returns ``base_version`` normalised to ``MAJOR.MINOR.PATCH`` when no commit
    warrants a release.
    """
    return _resolve(base_version, commits)[0]


def _entry(commit: ConventionalCommit, description: str | None = None) -> str:
    text = description if description is not None else commit.subject
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: list[ConventionalCommit] | tuple[ConventionalCommit, ...],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections (omitted when empty): ``### Breaking changes``, ``### Features``,
    ``### Fixes``, ``### Other changes``.  A breaking commit appears only in
    the breaking section, using its ``BREAKING CHANGE`` footer text when one
    exists and its subject otherwise.  Non-conventional messages go to
    *Other changes* using their first line.
    """
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in commits:
        if commit.breaking:
            if commit.breaking_descriptions:
                for description in commit.breaking_descriptions:
                    breaking.append(_entry(commit, description.split("\n")[0]))
            else:
                breaking.append(_entry(commit))
        elif commit.conventional and commit.type == "feat":
            features.append(_entry(commit))
        elif commit.conventional and commit.type == "fix":
            fixes.append(_entry(commit))
        else:
            other.append(_entry(commit))

    heading = f"## {version}" + (f" - {date}" if date else "")
    lines = [heading, ""]
    for title, entries in (
        ("Breaking changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other changes", other),
    ):
        if entries:
            lines.append(f"### {title}")
            lines.append("")
            lines.extend(entries)
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(
    base_version: str,
    messages: list[str] | tuple[str, ...],
    date: str | None = None,
) -> Release:
    """Parse ``messages``, compute the next version and render its notes."""
    commits = [parse_commit(message) for message in messages]
    version, applied = _resolve(base_version, commits)
    notes = render_release_notes(version, commits, date=date)
    return Release(
        base_version=base_version,
        next_version=version,
        bump=applied,
        notes=notes,
    )
