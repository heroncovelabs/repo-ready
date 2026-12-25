"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message into its Conventional Commits parts
(type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer and
subject).  Messages that do not follow the convention are returned with
``type`` set to ``None`` so they can still be listed in release notes.

``next_version`` computes the next SemVer version from a base version and a
list of commits:

- a breaking change bumps MAJOR, except while MAJOR is ``0`` (pre-1.0), where
  it bumps MINOR instead;
- a ``feat`` bumps MINOR (also while pre-1.0);
- a ``fix`` or ``perf`` bumps PATCH;
- anything else (including non-conventional commits) does not bump a version.

``render_release_notes`` produces Markdown grouped into breaking changes,
features, bug fixes and other changes, in input order within each group, so
the same input always yields the same output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, Union

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE):[ \t]?(?P<value>.*)$")
_TRAILER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*(?: #|: )")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased; it is ``None`` for non-conventional messages, in
    which case ``subject`` holds the first line of the message.
    ``breaking_description`` is the text of the ``BREAKING CHANGE`` footer, or
    ``None`` when there is no footer.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_description: Optional[str]
    body: str

    @property
    def conventional(self) -> bool:
        return self.type is not None


CommitLike = Union[str, ConventionalCommit]


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.

    Raises ``TypeError`` for non-string input and ``ValueError`` for a blank
    message.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = [line.rstrip() for line in message.strip().splitlines()]
    if not lines or not lines[0].strip():
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    rest = lines[1:]
    body = "\n".join(rest).strip()
    if match is None:
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            body=body,
        )

    breaking_description: Optional[str] = None
    footer_lines = _footer_lines(rest)
    if footer_lines is not None:
        breaking_description = footer_lines
    breaking = bool(match.group("bang")) or breaking_description is not None

    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=breaking,
        breaking_description=breaking_description,
        body=body,
    )


def _footer_lines(lines: list) -> Optional[str]:
    """Return the text of the first ``BREAKING CHANGE`` footer, if any.

    A footer value continues over following lines until a blank line or the
    next trailer (``Token: value``) starts.
    """
    for index, line in enumerate(lines):
        match = _FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("value").strip()]
        for follow in lines[index + 1:]:
            if not follow.strip() or _TRAILER_RE.match(follow) or _FOOTER_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[CommitLike]) -> list:
    if isinstance(commits, (str, bytes)):
        raise TypeError("commits must be an iterable of messages, not a single string")
    result = []
    for item in commits:
        if isinstance(item, ConventionalCommit):
            result.append(item)
        elif isinstance(item, str):
            result.append(parse_commit(item))
        else:
            raise TypeError("commits must contain strings or ConventionalCommit objects")
    return result


def _parse_version(version: str) -> Tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a string")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _bump_kind(commits: list) -> Optional[str]:
    if any(commit.breaking for commit in commits):
        return "major"
    if any(commit.type == "feat" for commit in commits):
        return "minor"
    if any(commit.type in ("fix", "perf") for commit in commits):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[CommitLike]) -> str:
    """Return the next version for ``base`` given ``commits``.

    When no commit requires a release the base version is returned unchanged
    (with any leading ``v`` removed).  ``ValueError`` is raised for a base
    version that is not ``MAJOR.MINOR.PATCH``.
    """
    major, minor, patch = _parse_version(base)
    kind = _bump_kind(_as_commits(commits))
    if kind == "major":
        if major == 0:
            # Pre-1.0: a breaking change moves the minor version.
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    if kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type in ("fix", "perf"):
        return "fix"
    return "other"


def render_release_notes(version: str, commits: Iterable[CommitLike]) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once, under its first matching group: breaking
    changes, features, fixes (``fix``/``perf``), then other changes.  Empty
    groups are omitted.
    """
    major, minor, patch = _parse_version(version)
    groups = {key: [] for key, _ in _SECTIONS}
    for commit in _as_commits(commits):
        groups[_section_key(commit)].append(_entry(commit))

    lines = [f"## {major}.{minor}.{patch}", ""]
    for key, title in _SECTIONS:
        if groups[key]:
            lines.extend([f"### {title}", ""])
            lines.extend(groups[key])
            lines.append("")
    if len(lines) == 2:
        lines.extend(["_No notable changes._", ""])
    return "\n".join(lines).rstrip("\n") + "\n"
