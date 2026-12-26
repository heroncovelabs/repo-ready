"""Conventional Commits parsing and deterministic SemVer release builder.

Three public entry points:

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject, body and footers).  Messages that do not follow the Conventional
  Commits header syntax are kept with ``conventional=False`` and ``type=None``
  instead of being rejected.
- :func:`next_version` computes the next SemVer ``MAJOR.MINOR.PATCH`` version
  from a base version and a commit list.
- :func:`render_release_notes` renders grouped Markdown release notes.

Version rules
-------------
For a stable base (``>= 1.0.0``):

- a breaking change bumps MAJOR and resets MINOR and PATCH;
- a ``feat`` bumps MINOR and resets PATCH;
- a ``fix`` bumps PATCH;
- anything else does not release.

For a pre-1.0 base (``0.y.z``), where the public API is unstable, the bump is
one level down:

- a breaking change bumps MINOR (``0.y.z`` -> ``0.(y+1).0``);
- a ``feat`` or ``fix`` bumps PATCH (``0.y.z`` -> ``0.y.(z+1)``).

If no commit warrants a release, :func:`next_version` returns the base version
unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "bump_level",
    "next_version",
    "render_release_notes",
]

# ``type(scope)!: description`` -- scope is optional and must be non-empty,
# the ``!`` marks a breaking change.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r":[ \t]+(?P<description>\S.*?)[ \t]*$"
)
# A footer line: ``Token: value`` or ``Token #value``; ``BREAKING CHANGE`` and
# ``BREAKING-CHANGE`` are the two special multi-word tokens.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]?|[ \t]+#)(?P<value>.*)$"
)
_SEMVER_BASE_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

# Release-note sections, in output order.
_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Bug Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (_SECTION_BREAKING, _SECTION_FEATURES, _SECTION_FIXES, _SECTION_OTHER)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lower-cased/stripped as written; ``type`` is
    ``None`` for non-conventional messages, and ``scope`` is ``None`` when the
    header has no scope.  ``breaking_description`` holds the text of the
    ``BREAKING CHANGE`` footer when present, else the subject description.
    """

    raw: str
    subject: str
    conventional: bool
    type: str | None
    scope: str | None
    description: str
    breaking: bool
    breaking_description: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


CommitInput = Union[str, ParsedCommit]


def _parse_footers(lines: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the subject into body lines and footers.

    A footer block starts at the first footer-looking line that follows a
    blank line.  Subsequent non-blank lines that do not look like a footer are
    continuation lines of the previous footer value.
    """
    start = None
    for index in range(1, len(lines)):
        if lines[index - 1].strip() == "" and _FOOTER_RE.match(lines[index]):
            start = index
            break
    if start is None:
        return lines, []

    footers: list[tuple[str, str]] = []
    for line in lines[start:]:
        match = _FOOTER_RE.match(line)
        if match:
            token = match.group("token")
            if token.upper().replace("-", " ") == "BREAKING CHANGE":
                token = "BREAKING CHANGE"
            footers.append((token, match.group("value").strip()))
        elif line.strip() and footers:
            token, value = footers[-1]
            footers[-1] = (token, (value + "\n" + line.strip()).strip())
        # Blank lines inside the footer block are ignored.
    return lines[:start], footers


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message into a :class:`ParsedCommit`."""
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    subject = lines[0].strip()

    header = _HEADER_RE.match(subject)
    rest = [line.rstrip() for line in lines[1:]]
    body_lines, footer_pairs = _parse_footers(rest)
    body = "\n".join(body_lines).strip()

    breaking_footers = [value for token, value in footer_pairs if token == "BREAKING CHANGE"]
    footers = tuple(footer_pairs)

    if header:
        type_ = header.group("type").lower()
        scope = header.group("scope")
        scope = scope.strip() if scope is not None else None
        description = header.group("description").strip()
        breaking = header.group("breaking") is not None or bool(breaking_footers)
        conventional = True
    else:
        type_ = None
        scope = None
        description = subject
        breaking = bool(breaking_footers)
        conventional = False

    breaking_description = None
    if breaking:
        breaking_description = breaking_footers[0] if breaking_footers else description

    return ParsedCommit(
        raw=message,
        subject=subject,
        conventional=conventional,
        type=type_,
        scope=scope,
        description=description,
        breaking=breaking,
        breaking_description=breaking_description,
        body=body,
        footers=footers,
    )


def _coerce(commit: CommitInput) -> ParsedCommit:
    if isinstance(commit, ParsedCommit):
        return commit
    if isinstance(commit, str):
        return parse_commit(commit)
    raise TypeError(f"commit must be str or ParsedCommit, not {type(commit).__name__}")


def _parse_base(base: str) -> tuple[int, int, int]:
    match = _SEMVER_BASE_RE.match(base.strip())
    if not match:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {base!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[CommitInput], base: str | None = None) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    When ``base`` is given and is pre-1.0 (``0.y.z``), breaking changes map to
    ``"minor"`` and features map to ``"patch"``.  Without ``base`` the stable
    rules apply.
    """
    pre_1_0 = False
    if base is not None:
        pre_1_0 = _parse_base(base)[0] == 0

    level: str | None = None
    rank = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        parsed = _coerce(commit)
        if parsed.breaking:
            candidate = "minor" if pre_1_0 else "major"
        elif parsed.type == "feat":
            candidate = "patch" if pre_1_0 else "minor"
        elif parsed.type == "fix":
            candidate = "patch"
        else:
            continue
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[CommitInput]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``base`` and ``commits``.

    Returns ``base`` (normalised without a leading ``v``) when no commit
    warrants a release.  Raises :class:`ValueError` for a malformed base.
    """
    major, minor, patch = _parse_base(base)
    level = bump_level(commits, base=f"{major}.{minor}.{patch}")
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_for(commit: ParsedCommit) -> str:
    if commit.breaking:
        return _SECTION_BREAKING
    if commit.type == "feat":
        return _SECTION_FEATURES
    if commit.type == "fix":
        return _SECTION_FIXES
    return _SECTION_OTHER


def _sort_key(commit: ParsedCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.description.lower(), commit.description)


def _entry(commit: ParsedCommit) -> str:
    text = commit.breaking_description if commit.breaking and commit.breaking_description else commit.description
    text = " ".join(text.split())
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[CommitInput],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version`` grouped by change kind.

    Sections appear in the order Breaking Changes, Features, Bug Fixes, Other
    Changes; empty sections are omitted.  Entries inside a section are sorted
    by scope, then description, so output does not depend on commit order.
    Breaking commits appear only under Breaking Changes.
    """
    groups: dict[str, list[ParsedCommit]] = {name: [] for name in _SECTION_ORDER}
    for commit in (_coerce(c) for c in commits):
        groups[_section_for(commit)].append(commit)

    heading = f"## [{version}]" + (f" - {date}" if date else "")
    lines = [heading, ""]
    for name in _SECTION_ORDER:
        entries = sorted(groups[name], key=_sort_key)
        if not entries:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.extend(_entry(commit) for commit in entries)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
