"""Conventional Commits parsing, SemVer next-version and release notes.

- ``parse_commit`` splits a commit message into type, optional scope, the
  ``!`` breaking marker, a ``BREAKING CHANGE`` footer and the subject.
  Messages that do not follow the Conventional Commits header format are
  returned with ``type=None`` instead of being rejected.
- ``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base
  version and a list of commits.  Versions below 1.0.0 follow the pre-1.0
  convention: breaking changes bump MINOR, features and fixes bump PATCH.
- ``render_release_notes`` renders deterministic grouped Markdown: breaking
  changes, features, fixes and other changes, in that order.  Within a
  group the input order is kept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple, Union

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_commits",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*\S[^()\r\n]*)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<desc>.*)$")
_TOKEN_RE = re.compile(r"^[A-Za-z][\w-]*(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.  ``type`` is ``None`` for non-conventional commits."""

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""
    raw: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.

    Raises ``TypeError`` for non-string input and ``ValueError`` for an empty
    message.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("commit message is empty")

    lines = text.split("\n")
    header = lines[0].strip()
    body_lines = [line.rstrip() for line in lines[1:]]
    body = "\n".join(body_lines).strip()

    breaking = False
    breaking_description: Optional[str] = None
    for index, line in enumerate(body_lines):
        footer = _FOOTER_RE.match(line)
        if footer is None:
            continue
        breaking = True
        parts = [footer.group("desc").strip()]
        for continuation in body_lines[index + 1 :]:
            if (
                not continuation.strip()
                or _TOKEN_RE.match(continuation)
                or _FOOTER_RE.match(continuation)
            ):
                break
            parts.append(continuation.strip())
        breaking_description = " ".join(part for part in parts if part) or None
        break

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=breaking,
            breaking_description=breaking_description,
            body=body,
            raw=text,
        )
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=breaking or bool(match.group("bang")),
        breaking_description=breaking_description,
        body=body,
        raw=text,
    )


def parse_commits(messages: Iterable[str]) -> List[ConventionalCommit]:
    """Parse several commit messages, keeping their order."""
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of commit messages, not a str")
    return [
        message if isinstance(message, ConventionalCommit) else parse_commit(message)
        for message in messages
    ]


def parse_version(version: str) -> Tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed by ``v``).

    Raises ``TypeError`` for non-string input and ``ValueError`` otherwise.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(
    base: str, commits: Iterable[Union[str, ConventionalCommit]]
) -> str:
    """Return the next version for ``base`` given ``commits``.

    With no bump-worthy commits the base version is returned unchanged
    (without a ``v`` prefix).
    """
    major, minor, patch = parse_version(base)
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a str")
    parsed = parse_commits(commits)
    breaking = any(commit.breaking for commit in parsed)
    feature = any(commit.type == "feat" for commit in parsed)
    fix = any(commit.type == "fix" for commit in parsed)

    if major == 0:
        # Pre-1.0: breaking changes bump MINOR, features and fixes bump PATCH.
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch}"

    if breaking:
        return f"{major + 1}.0.0"
    if feature:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _bullet(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str, commits: Iterable[Union[str, ConventionalCommit]]
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections appear in the order breaking changes, features, fixes, other
    changes.  Empty sections are omitted.  The output ends with a newline.
    """
    major, minor, patch = parse_version(version)
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a str")
    groups = {key: [] for key, _ in _SECTIONS}
    for commit in parse_commits(commits):
        if commit.breaking:
            key = "breaking"
        elif commit.type == "feat":
            key = "feat"
        elif commit.type == "fix":
            key = "fix"
        else:
            key = "other"
        groups[key].append(commit)

    lines = [f"## {major}.{minor}.{patch}", ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        for commit in groups[key]:
            lines.append(_bullet(commit))
            if commit.breaking and commit.breaking_description:
                lines.append(f"  - {commit.breaking_description}")
        lines.append("")
    if len(lines) == 2:
        lines.append("_No notable changes._")
        lines.append("")
    return "\n".join(lines)
