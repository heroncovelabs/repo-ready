"""Conventional Commits parsing and deterministic SemVer release building.

- :func:`parse_commit` turns one commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are kept as
  non-conventional commits (``type is None``) rather than rejected.
- :func:`bump_level` / :func:`next_version` compute the next SemVer version from a
  base ``MAJOR.MINOR.PATCH`` version and a commit list.  Pre-1.0 (``0.x``) rules
  apply while the major version is ``0``: a breaking change bumps the minor
  version and a feature or fix bumps the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in a fixed
  order: breaking changes, features, bug fixes, other changes.

All functions are pure and deterministic: the same inputs always produce the same
output, and no clock or environment is consulted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "BREAKING_FOOTER_TOKENS",
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

BREAKING_FOOTER_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]*| #)(?P<value>.*)$"
)
_SEMVER_CORE_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:\+[0-9A-Za-z.-]+)?$"
)

# Commit types shown under their own release-notes heading.
_SECTION_TITLES = {
    "feat": "Features",
    "fix": "Bug Fixes",
}
# Types that produce a patch-level release when no feature or breaking change exists.
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional messages, in which case ``subject``
    is the first line of the message and ``breaking`` is always ``False``.
    ``breaking_description`` is the text of the ``BREAKING CHANGE`` footer, if any.
    """

    raw: str
    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _parse_footers(lines: Sequence[str]) -> list[tuple[str, str]]:
    footers: list[tuple[str, str]] = []
    for line in lines:
        match = _FOOTER_RE.match(line)
        if match:
            footers.append((match.group("token"), match.group("value").strip()))
        elif footers and line.strip():
            # Continuation line of the previous footer value.
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + line.strip()).strip())
        elif footers:
            # Blank line inside a footer section: keep it as part of the value.
            token, value = footers[-1]
            footers[-1] = (token, value + "\n")
    return [(token, value.rstrip()) for token, value in footers]


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`.

    The first line is the header ``type(scope)!: subject``.  Following lines form the
    body; a footer section starts at the first line after a blank line that looks
    like ``Token: value`` or ``Token #value``.  A footer whose token is
    ``BREAKING CHANGE`` (or ``BREAKING-CHANGE``) marks the commit as breaking.
    """
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    # Locate where the footer section begins: first footer-like line after a blank line.
    footer_start = None
    for index in range(1, len(rest)):
        if rest[index - 1].strip() == "" and _FOOTER_RE.match(rest[index]):
            footer_start = index
            break
    body_lines = rest if footer_start is None else rest[:footer_start]
    footer_lines = [] if footer_start is None else rest[footer_start:]
    body = "\n".join(body_lines).strip()
    footers = tuple(_parse_footers(footer_lines))

    match = _HEADER_RE.match(header)
    if not match:
        return ConventionalCommit(
            raw=message,
            type=None,
            subject=header,
            body="\n".join(rest).strip(),
            footers=(),
        )

    breaking_descriptions = [value for token, value in footers if token in BREAKING_FOOTER_TOKENS]
    is_breaking = bool(match.group("breaking")) or bool(breaking_descriptions)
    description = breaking_descriptions[0] if breaking_descriptions else None
    return ConventionalCommit(
        raw=message,
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=match.group("scope"),
        breaking=is_breaking,
        breaking_description=description,
        body=body,
        footers=footers,
    )


def _parse_base_version(base: str) -> tuple[int, int, int]:
    match = _SEMVER_CORE_RE.match(base.strip())
    if not match:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {base!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commit list.

    Breaking commits win over features, features over fixes/perf.  Non-conventional
    commits and other types (docs, chore, ...) do not cause a release.
    """
    level: str | None = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            continue
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the next version after ``base`` for ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed; build metadata is
    ignored).  If no commit calls for a release, ``base`` is returned unchanged.

    Rules:

    - Major ``>= 1``: breaking -> major bump; feature -> minor; fix/perf -> patch.
    - Major ``0`` (pre-1.0): breaking -> minor bump (``0.x.y`` -> ``0.(x+1).0``);
      feature, fix or perf -> patch bump.
    """
    major, minor, patch = _parse_base_version(base)
    level = bump_level(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ConventionalCommit) -> list[str]:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {prefix}{commit.subject}"]
    if commit.breaking_description:
        lines.append(f"  - BREAKING CHANGE: {commit.breaking_description.splitlines()[0]}")
    return lines


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear in this order, and empty sections are omitted:
    ``### Breaking Changes``, ``### Features``, ``### Bug Fixes``, ``### Other Changes``.
    A breaking commit appears only under Breaking Changes.  Within each section commits
    keep their input order, so the output is deterministic for a given commit list.
    Non-conventional commits are listed under Other Changes by their subject.
    """
    breaking: list[ConventionalCommit] = []
    features: list[ConventionalCommit] = []
    fixes: list[ConventionalCommit] = []
    other: list[ConventionalCommit] = []
    for commit in commits:
        if commit.breaking:
            breaking.append(commit)
        elif commit.type == "feat":
            features.append(commit)
        elif commit.type == "fix":
            fixes.append(commit)
        else:
            other.append(commit)

    heading = f"## {version}"
    if date:
        heading += f" ({date})"
    out: list[str] = [heading, ""]
    sections = (
        ("Breaking Changes", breaking),
        (_SECTION_TITLES["feat"], features),
        (_SECTION_TITLES["fix"], fixes),
        ("Other Changes", other),
    )
    for title, items in sections:
        if not items:
            continue
        out.append(f"### {title}")
        out.append("")
        for commit in items:
            out.extend(_entry(commit))
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
