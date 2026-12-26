"""Conventional Commits parsing and deterministic SemVer release builder.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footers,
  subject and body).  Messages that do not follow the Conventional Commits
  header format are kept as non-conventional commits (``type`` is ``None``).
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a commit list.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, bug fixes, other changes.

Bump rules (base version ``X.Y.Z``):

- any breaking commit -> ``MAJOR`` bump (``X+1.0.0``); for pre-1.0 versions
  (``0.Y.Z``) the breaking change bumps ``MINOR`` instead (``0.Y+1.0``);
- otherwise any ``feat`` commit -> ``MINOR`` bump (``X.Y+1.0``); for pre-1.0
  versions it bumps ``PATCH`` instead (``0.Y.Z+1``);
- otherwise any ``fix`` or ``perf`` commit -> ``PATCH`` bump;
- otherwise there is no release-worthy change and the base is returned as is.

Everything is pure and deterministic: no clock, no environment, and the
output depends only on the arguments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, Union

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*(?: #|: )")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BUMP_ORDER = {"patch": 0, "minor": 1, "major": 2}


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lower-cased for the type and kept verbatim for
    the scope.  ``breaking`` is true when the header has ``!`` or a
    ``BREAKING CHANGE``/``BREAKING-CHANGE`` footer exists.  ``conventional`` is
    false for messages whose header is not ``type[(scope)][!]: subject``; those
    have ``type`` ``None`` and only bump the version when they carry a
    ``BREAKING CHANGE`` footer.
    """

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    body: str = ""
    breaking: bool = False
    breaking_descriptions: tuple[str, ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse a single commit message (subject line, optional body/footers)."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    rest = lines[1:]

    body_lines = rest
    while body_lines and not body_lines[0].strip():
        body_lines = body_lines[1:]
    while body_lines and not body_lines[-1].strip():
        body_lines = body_lines[:-1]

    breaking_descriptions: list[str] = []
    body_out: list[str] = []
    footer: Optional[list[str]] = None  # parts of an open BREAKING CHANGE footer
    for line in body_lines:
        match = _BREAKING_FOOTER_RE.match(line)
        if match:
            if footer is not None:
                breaking_descriptions.append(_join_footer(footer))
            footer = [match.group("text").strip()]
        elif footer is not None and line.strip() and not _FOOTER_RE.match(line):
            footer.append(line.strip())  # continuation line of the footer
        else:
            if footer is not None:
                breaking_descriptions.append(_join_footer(footer))
                footer = None
            body_out.append(line)
    if footer is not None:
        breaking_descriptions.append(_join_footer(footer))
    breaking_descriptions = [d for d in breaking_descriptions if d]

    body = "\n".join(body_out).strip("\n")

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            body=body,
            breaking=bool(breaking_descriptions),
            breaking_descriptions=tuple(breaking_descriptions),
        )

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    breaking = bool(match.group("bang")) or bool(breaking_descriptions)
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        body=body,
        breaking=breaking,
        breaking_descriptions=tuple(breaking_descriptions),
    )


def _join_footer(parts: list[str]) -> str:
    return " ".join(p for p in parts if p).strip()


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed)."""
    match = _VERSION_RE.match(version.strip() if isinstance(version, str) else "")
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


CommitLike = Union[str, ParsedCommit]


def _as_parsed(commits: Iterable[CommitLike]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[CommitLike], base_version: Optional[str] = None) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    When ``base_version`` is given and is pre-1.0 (``0.Y.Z``), breaking
    changes map to ``"minor"`` and features map to ``"patch"``.
    """
    pre_1_0 = False
    if base_version is not None:
        pre_1_0 = parse_version(base_version)[0] == 0

    level: Optional[str] = None
    for commit in _as_parsed(commits):
        if commit.breaking:
            candidate = "minor" if pre_1_0 else "major"
        elif commit.type == "feat":
            candidate = "patch" if pre_1_0 else "minor"
        elif commit.type in ("fix", "perf"):
            candidate = "patch"
        else:
            continue
        if level is None or _BUMP_ORDER[candidate] > _BUMP_ORDER[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the next version for ``base_version`` given ``commits``.

    Without release-worthy commits the base version is returned unchanged.
    """
    major, minor, patch = parse_version(base_version)
    level = bump_level(commits, base_version)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


_SECTIONS = (
    "Breaking Changes",
    "Features",
    "Bug Fixes",
    "Other Changes",
)


def _section_for(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type in ("fix", "perf"):
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ParsedCommit) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if commit.breaking_descriptions:
        detail = "; ".join(commit.breaking_descriptions)
        return f"- {text} (BREAKING: {detail})"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Sequence[CommitLike],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once: breaking commits under *Breaking Changes*,
    otherwise under *Features*, *Bug Fixes* or *Other Changes* according to
    their type.  Empty sections are omitted and commits keep their input
    order within a section, so the output is deterministic.
    """
    parse_version(version)
    groups: dict[str, list[str]] = {name: [] for name in _SECTIONS}
    for commit in _as_parsed(commits):
        groups[_section_for(commit)].append(_entry(commit))

    heading = f"## [{version.strip().lstrip('v')}]"
    if date is not None:
        heading += f" - {date}"
    lines = [heading, ""]
    for name in _SECTIONS:
        if not groups[name]:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.extend(groups[name])
        lines.append("")
    if len(lines) == 2:
        lines.append("No notable changes.")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
