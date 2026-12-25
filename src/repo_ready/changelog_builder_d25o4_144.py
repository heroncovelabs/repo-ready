"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message into its Conventional Commits parts:
``type``, optional ``scope``, the ``!`` breaking marker, the ``subject``, the
body and the footers.  A ``BREAKING CHANGE`` (or ``BREAKING-CHANGE``) footer
also marks the commit as breaking.  Messages whose header does not follow the
convention are returned with ``conventional=False`` and never bump a version.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base version
and a list of commit messages:

- a breaking change bumps MAJOR when the base is ``>= 1.0.0``;
- for pre-1.0 bases (``0.x.y``) a breaking change bumps MINOR instead and
  resets PATCH (``0.2.3`` -> ``0.3.0``);
- a ``feat`` bumps MINOR when the base is ``>= 1.0.0``; for ``0.x`` it bumps
  PATCH (the minor version is reserved for breaking changes);
- a ``fix`` bumps PATCH;
- when no commit is releasable the base version is returned unchanged.

``render_release_notes`` renders Markdown release notes.  Each commit appears
in exactly one group, and the groups are always emitted in this order:
``BREAKING CHANGES``, ``Features``, ``Bug Fixes``, ``Other Changes``.  Empty
groups are omitted and commits keep their input order inside each group.
"""

from __future__ import annotations

import datetime as _datetime
import re
from dataclasses import dataclass

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*): (?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_BASE_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type``, ``scope`` and ``breaking_description`` are ``None`` when absent.
    For non-conventional messages ``subject`` is the first line of the message,
    ``type`` and ``scope`` are ``None`` and ``breaking`` is ``False``.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    body: str
    footers: tuple[tuple[str, str], ...]


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit ``message`` into a :class:`ParsedCommit`.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message must not be empty")

    lines = text.split("\n")
    header = lines[0].strip()
    rest = lines[1:]
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            body="\n".join(rest).strip(),
            footers=(),
        )

    body_lines: list[str] = []
    footers: list[tuple[str, str]] = []
    for line in rest:
        footer = _FOOTER_RE.match(line)
        if footer is not None and (footers or not body_lines or not body_lines[-1].strip()):
            footers.append((footer.group("token"), footer.group("value").strip()))
        elif footers:
            # Continuation lines belong to the most recent footer value.
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line}".strip())
        else:
            body_lines.append(line)

    breaking_values = [value for token, value in footers if token in _BREAKING_TOKENS]
    breaking = bool(match.group("bang")) or bool(breaking_values)
    description = breaking_values[0] if breaking_values else None
    if description is None and match.group("bang"):
        description = match.group("subject")
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_description=description,
        body="\n".join(body_lines).strip(),
        footers=tuple(footers),
    )


def _parse_base(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("base version must be a str")
    match = _BASE_RE.match(version.strip())
    if match is None:
        raise ValueError(
            f"invalid base version {version!r} (expected MAJOR.MINOR.PATCH)"
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _coerce_commits(commits: list[str] | tuple[str, ...]) -> list[ParsedCommit]:
    if isinstance(commits, str) or not isinstance(commits, (list, tuple)):
        raise TypeError("commits must be a list of commit messages")
    parsed: list[ParsedCommit] = []
    for message in commits:
        if isinstance(message, ParsedCommit):
            parsed.append(message)
        else:
            parsed.append(parse_commit(message))
    return parsed


def next_version(base: str, commits: list[str] | tuple[str, ...]) -> str:
    """Return the next version after ``base`` for the commit messages.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (an optional leading ``v`` is
    accepted).  ``commits`` is a list of raw commit messages (already parsed
    :class:`ParsedCommit` objects are accepted too).  Non-conventional commits
    are ignored.  Raises :class:`TypeError` for non-string inputs and
    :class:`ValueError` for a malformed base version or an empty commit
    message.
    """
    major, minor, patch = _parse_base(base)
    parsed = _coerce_commits(commits)
    breaking = any(commit.breaking for commit in parsed)
    features = any(commit.conventional and commit.type == "feat" for commit in parsed)
    fixes = any(commit.conventional and commit.type == "fix" for commit in parsed)

    if breaking:
        if major >= 1:
            return f"{major + 1}.0.0"
        return f"0.{minor + 1}.0"
    if features:
        if major >= 1:
            return f"{major}.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if fixes:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


_GROUPS: tuple[tuple[str, str], ...] = (
    ("breaking", "BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


def _group_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _entry_line(commit: ParsedCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}**: {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: list[str] | tuple[str, ...],
    date: str | None = None,
) -> str:
    """Render deterministic Markdown release notes for ``version``.

    The heading is ``## [version]`` plus `` - date`` when ``date`` (an ISO
    ``YYYY-MM-DD`` string) is given.  Breaking changes are listed first and
    show their ``BREAKING CHANGE`` description, then features, fixes and other
    changes.  Raises :class:`TypeError` for non-string inputs and
    :class:`ValueError` for an empty version, an invalid date or an empty
    commit message.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    if not version.strip():
        raise ValueError("version must not be empty")
    heading = f"## [{version.strip()}]"
    if date is not None:
        if not isinstance(date, str):
            raise TypeError("date must be a str")
        if _DATE_RE.match(date) is None:
            raise ValueError(f"invalid date {date!r} (expected YYYY-MM-DD)")
        try:
            _datetime.date.fromisoformat(date)
        except ValueError:
            raise ValueError(f"invalid date {date!r} (expected YYYY-MM-DD)") from None
        heading += f" - {date}"

    parsed = _coerce_commits(commits)
    buckets: dict[str, list[ParsedCommit]] = {key: [] for key, _ in _GROUPS}
    for commit in parsed:
        buckets[_group_of(commit)].append(commit)

    lines: list[str] = [heading, ""]
    for key, title in _GROUPS:
        group = buckets[key]
        if not group:
            continue
        lines.append(f"### {title}")
        lines.append("")
        for commit in group:
            lines.append(_entry_line(commit))
            if (
                key == "breaking"
                and commit.breaking_description
                and commit.breaking_description != commit.subject
            ):
                lines.append(f"  - BREAKING CHANGE: {commit.breaking_description}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
