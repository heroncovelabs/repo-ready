"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns one commit message into a :class:`ConventionalCommit`:
the ``type``, optional ``scope``, the ``!`` breaking marker, the subject, the
body and any ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer.  A message that
does not follow the Conventional Commits header format is still returned, with
``conventional`` set to ``False`` and ``type``/``scope`` set to ``None``.

``next_version`` computes the next SemVer version from a base
``MAJOR.MINOR.PATCH`` version and a list of commits:

- a breaking change bumps MAJOR when MAJOR >= 1, and MINOR when MAJOR is 0;
- a ``feat`` bumps MINOR (any MAJOR);
- a ``fix`` bumps PATCH;
- every other commit (including non-conventional ones) does not bump.

``render_release_notes`` renders deterministic Markdown release notes grouped
as *Breaking changes*, *Features*, *Fixes* and *Other changes*.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_commits",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_BREAKING_TITLE = "Breaking changes"
_FEATURE_TITLE = "Features"
_FIX_TITLE = "Fixes"
_OTHER_TITLE = "Other changes"


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased; ``scope`` is ``None`` when absent.  ``subject`` is
    the header subject for conventional commits and the first line otherwise.
    ``breaking_description`` is the text of the ``BREAKING CHANGE`` footer, or
    ``None`` when the commit has no such footer.  ``breaking`` is true for a
    ``!`` marker or a breaking footer.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    body: str
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or blank, or if a ``BREAKING CHANGE``
    footer has no description.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")

    lines = [line.rstrip() for line in message.replace("\r\n", "\n").split("\n")]
    header = lines[0].strip()
    header_match = _HEADER_RE.match(header)
    scope = None
    if header_match is not None and header_match.group("scope") is not None:
        scope = header_match.group("scope").strip() or None
        if scope is None:
            header_match = None

    if header_match is None:
        body = "\n".join(lines[1:]).strip()
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            body=body,
            conventional=False,
        )

    breaking_description: str | None = None
    body_lines: list[str] = []
    for line in lines[1:]:
        footer = _BREAKING_RE.match(line)
        if footer is not None:
            value = footer.group("value").strip()
            if not value:
                raise ValueError("BREAKING CHANGE footer must have a description")
            breaking_description = value
            continue
        body_lines.append(line)

    return ConventionalCommit(
        type=header_match.group("type").lower(),
        scope=scope,
        subject=header_match.group("subject").strip(),
        breaking=bool(header_match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body="\n".join(body_lines).strip(),
        conventional=True,
    )


def parse_commits(messages: Iterable[str]) -> list[ConventionalCommit]:
    """Parse every message in ``messages`` and return them in input order.

    Raises :class:`TypeError` if ``messages`` is a string or not iterable.
    """
    if isinstance(messages, str) or not isinstance(messages, Iterable):
        raise TypeError("messages must be an iterable of str")
    return [parse_commit(message) for message in messages]


def _coerce_commits(commits: Iterable[ConventionalCommit | str]) -> list[ConventionalCommit]:
    if isinstance(commits, str) or not isinstance(commits, Iterable):
        raise TypeError("commits must be an iterable of commits or messages")
    result: list[ConventionalCommit] = []
    for commit in commits:
        if isinstance(commit, ConventionalCommit):
            result.append(commit)
        elif isinstance(commit, str):
            result.append(parse_commit(commit))
        else:
            raise TypeError("each commit must be a ConventionalCommit or str")
    return result


def _parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid version {version!r}: expected MAJOR.MINOR.PATCH")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def next_version(base: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (an optional leading ``v`` is
    accepted).  The highest bump wins:

    - breaking change: MAJOR+1 (resetting MINOR and PATCH) when MAJOR >= 1;
      for pre-1.0 versions (MAJOR 0) it bumps MINOR instead;
    - ``feat``: MINOR+1 (resetting PATCH);
    - ``fix``: PATCH+1;
    - anything else, including non-conventional commits: no bump.

    With no bumping commits the base version is returned unchanged.

    Raises :class:`TypeError` / :class:`ValueError` for a malformed ``base`` or
    a commit that is neither a :class:`ConventionalCommit` nor a string.
    """
    major, minor, patch = _parse_version(base)
    parsed = _coerce_commits(commits)

    breaking = any(commit.breaking for commit in parsed)
    features = any(commit.conventional and commit.type == "feat" for commit in parsed)
    fixes = any(commit.conventional and commit.type == "fix" for commit in parsed)

    if breaking:
        if major >= 1:
            major, minor, patch = major + 1, 0, 0
        else:
            minor, patch = minor + 1, 0
    elif features:
        minor, patch = minor + 1, 0
    elif fixes:
        patch += 1
    return f"{major}.{minor}.{patch}"


def _entry_line(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.scope is not None:
        text = f"**{commit.scope}**: {text}"
    if commit.breaking and commit.breaking_description:
        text = f"{text} ({commit.breaking_description})"
    return f"- {text}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.breaking_description or "")


def render_release_notes(
    version: str, commits: Iterable[ConventionalCommit | str]
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    The output starts with ``## [version]`` and then contains only the
    non-empty sections, in this order: ``### Breaking changes``,
    ``### Features``, ``### Fixes`` and ``### Other changes``.  A commit is
    listed once, in the first section that applies: breaking commits go to
    *Breaking changes*, ``feat`` to *Features*, ``fix`` to *Fixes*, and
    everything else (other types and non-conventional messages) to
    *Other changes*.  Entries inside a section are sorted by scope, subject and
    breaking description so the output does not depend on commit order.
    Lines end with a single newline.

    Raises :class:`TypeError` / :class:`ValueError` for a malformed ``version``
    or an invalid commit entry.
    """
    _parse_version(version)
    parsed = _coerce_commits(commits)

    groups: dict[str, list[ConventionalCommit]] = {
        _BREAKING_TITLE: [],
        _FEATURE_TITLE: [],
        _FIX_TITLE: [],
        _OTHER_TITLE: [],
    }
    for commit in sorted(parsed, key=_sort_key):
        if commit.breaking:
            groups[_BREAKING_TITLE].append(commit)
        elif commit.conventional and commit.type == "feat":
            groups[_FEATURE_TITLE].append(commit)
        elif commit.conventional and commit.type == "fix":
            groups[_FIX_TITLE].append(commit)
        else:
            groups[_OTHER_TITLE].append(commit)

    lines = [f"## [{version.strip()}]"]
    for title, group in groups.items():
        if not group:
            continue
        lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry_line(commit) for commit in group)
    if len(lines) == 1:
        lines.extend(["", "_No notable changes._"])
    return "\n".join(lines) + "\n"
