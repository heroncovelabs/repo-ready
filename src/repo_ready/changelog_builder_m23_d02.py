"""Conventional Commits parser and deterministic SemVer release builder.

- :func:`parse_commit` parses one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are returned with
  ``type`` set to ``None`` instead of raising.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a list of commits.  Breaking changes bump the major
  version; ``feat`` bumps the minor version and ``fix`` bumps the patch
  version.  While the major version is ``0`` (pre-1.0), a breaking change
  bumps the minor version instead and ``feat``/``fix`` bump the patch version,
  because every minor release may contain breaking changes.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order: breaking changes, features, fixes, other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*(?:: | #)|^BREAKING CHANGE(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_GROUPS = (
    ("breaking", "Breaking changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional commits, in which case ``subject``
    is the first line of the message and ``scope``/``breaking`` are unset.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message following the Conventional Commits spec.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or blank.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message must not be empty")

    lines = text.split("\n")
    header = lines[0].rstrip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(type=None, scope=None, subject=header.strip())

    rest = lines[1:]
    body_lines = rest[1:] if rest and rest[0].strip() == "" else rest
    body = "\n".join(body_lines).strip("\n")

    breaking_text: Optional[str] = None
    collecting = False
    for line in body_lines:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            breaking_text = footer.group("text").strip()
            collecting = True
            continue
        if collecting:
            if line.strip() == "" or _FOOTER_RE.match(line):
                collecting = False
            else:
                breaking_text = f"{breaking_text}\n{line.strip()}".strip()

    breaking = match.group("breaking") is not None or breaking_text is not None
    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_description=breaking_text if breaking_text is not None else None,
        body=body,
    )


def _parse_base(base: str) -> tuple:
    if not isinstance(base, str):
        raise TypeError("base version must be a string")
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def next_version(
    base: str, commits: Iterable[Union[str, ParsedCommit]]
) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``commits``.

    ``commits`` may contain raw commit messages or :class:`ParsedCommit`
    objects.  When no commit calls for a release, ``base`` is returned in its
    normalized ``MAJOR.MINOR.PATCH`` form.  Raises :class:`ValueError` for a
    malformed base version.
    """
    major, minor, patch = _parse_base(base)

    level = 0  # 0 = none, 1 = patch, 2 = minor, 3 = major
    for commit in commits:
        parsed = parse_commit(commit) if isinstance(commit, str) else commit
        if not isinstance(parsed, ParsedCommit):
            raise TypeError("commits must be strings or ParsedCommit objects")
        if parsed.breaking:
            level = max(level, 3)
        elif parsed.type == "feat":
            level = max(level, 2)
        elif parsed.type == "fix":
            level = max(level, 1)

    if level == 0:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        # Pre-1.0: a breaking change bumps the minor version; everything else
        # is a compatible change and bumps the patch version.
        if level == 3:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if level == 3:
        return f"{major + 1}.0.0"
    if level == 2:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ParsedCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    commits: Iterable[Union[str, ParsedCommit]], version: Optional[str] = None
) -> str:
    """Render grouped Markdown release notes for ``commits``.

    Sections appear in the order breaking changes, features, fixes and other
    changes; empty sections are omitted.  Within a section entries are sorted
    by scope and subject, so the output does not depend on input order.  A
    breaking commit is listed only under breaking changes.  When ``version``
    is given, a ``## [version]`` heading starts the notes.
    """
    buckets: dict = {key: [] for key, _ in _GROUPS}
    for commit in commits:
        parsed = parse_commit(commit) if isinstance(commit, str) else commit
        if not isinstance(parsed, ParsedCommit):
            raise TypeError("commits must be strings or ParsedCommit objects")
        if parsed.breaking:
            key = "breaking"
        elif parsed.type == "feat":
            key = "feat"
        elif parsed.type == "fix":
            key = "fix"
        else:
            key = "other"
        buckets[key].append(parsed)

    out: list = []
    if version is not None:
        out.append(f"## [{version}]")
    for key, title in _GROUPS:
        items = sorted(buckets[key], key=lambda c: (c.scope or "", c.subject))
        if not items:
            continue
        if out:
            out.append("")
        out.append(f"### {title}")
        out.append("")
        out.extend(_entry(c) for c in items)
    return "\n".join(out) + "\n" if out else ""
