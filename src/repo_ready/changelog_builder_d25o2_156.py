"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits one commit message into its Conventional Commits
parts (type, optional scope, ``!`` breaking marker, subject, body and
footers).  Messages that do not follow the convention are still returned,
flagged with ``conventional=False``, so callers can list them under "other".

``next_version`` computes the next SemVer version from a base ``MAJOR.MINOR.PATCH``
version and a list of commit messages:

- any breaking change bumps ``major``; while the major version is ``0``
  (pre-1.0) a breaking change bumps ``minor`` instead;
- otherwise any ``feat`` bumps ``minor``;
- otherwise any ``fix`` or ``perf`` bumps ``patch``;
- otherwise there is nothing to release and the base version is returned
  unchanged.

``render_release_notes`` renders grouped Markdown for one release, with the
sections ordered Breaking Changes, Features, Fixes and Other Changes.  Empty
sections are omitted.  A breaking commit is listed only under Breaking
Changes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "bump_kind",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ ]|[ ]#)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_BASE_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, and
    ``subject`` is then the whole first line.  ``footers`` is a tuple of
    ``(token, value)`` pairs; ``breaking_description`` is the value of the
    first ``BREAKING CHANGE`` footer, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    footers: tuple[tuple[str, str], ...]
    body: str
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for a non-string and :class:`ValueError` for an
    empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("commit message must not be empty")

    lines = text.split("\n")
    header = lines[0].rstrip()
    rest = lines[1:]
    body_lines: list[str] = []
    footer_lines: list[str] = []
    in_footer = False
    seen_blank = False
    for line in rest:
        if not line.strip():
            seen_blank = True
            if not in_footer:
                body_lines.append(line)
            continue
        if seen_blank and _FOOTER_RE.match(line) is not None:
            in_footer = True
        if in_footer:
            footer_lines.append(line)
        else:
            body_lines.append(line)

    footers = _parse_footers(footer_lines)
    body = "\n".join(body_lines).strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            footers=tuple(footers),
            body=body,
            conventional=False,
        )

    breaking_notes = [value for token, value in footers if token in _BREAKING_TOKENS]
    breaking = bool(match.group("bang")) or bool(breaking_notes)
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_description=breaking_notes[0] if breaking_notes else None,
        footers=tuple(footers),
        body=body,
        conventional=True,
    )


def _parse_footers(lines: list[str]) -> list[tuple[str, str]]:
    """Turn footer lines into ``(token, value)`` pairs.

    Lines that do not start a new footer continue the previous value.
    """
    footers: list[tuple[str, str]] = []
    for line in lines:
        match = _FOOTER_RE.match(line)
        if match is not None:
            footers.append((match.group("token"), match.group("value").strip()))
        elif footers:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
    return footers


def _as_commits(messages: Iterable[str]) -> list[ConventionalCommit]:
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not a single str")
    commits: list[ConventionalCommit] = []
    for message in messages:
        commits.append(parse_commit(message))
    return commits


def bump_kind(commits: Iterable[ConventionalCommit]) -> str:
    """Return the SemVer level the parsed ``commits`` require.

    The result is ``"major"``, ``"minor"``, ``"patch"`` or ``"none"``.  This
    level is independent of the base version; pre-1.0 handling happens in
    :func:`next_version`.
    """
    level = "none"
    rank = {"none": 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if not isinstance(commit, ConventionalCommit):
            raise TypeError("commits must be ConventionalCommit instances")
        if commit.breaking:
            candidate = "major"
        elif commit.conventional and commit.type == "feat":
            candidate = "minor"
        elif commit.conventional and commit.type in ("fix", "perf"):
            candidate = "patch"
        else:
            candidate = "none"
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def _parse_base(base: str) -> tuple[int, int, int]:
    if not isinstance(base, str):
        raise TypeError("base version must be a str")
    match = _BASE_RE.match(base.strip())
    if match is None:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {base!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next SemVer version after ``base`` for commit ``messages``.

    ``base`` is ``MAJOR.MINOR.PATCH`` (an optional leading ``v`` is accepted).
    With no releasable commits the base is returned unchanged.

    Pre-1.0 rules (major ``0``): a breaking change bumps the minor version
    and a ``feat`` or ``fix`` bumps the patch version.  From 1.0.0 onwards a
    breaking change bumps major, ``feat`` bumps minor and ``fix``/``perf``
    bump patch.  Bumping a level resets the lower levels to zero.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for a malformed ``base``.
    """
    major, minor, patch = _parse_base(base)
    level = bump_kind(_as_commits(messages))
    if level == "none":
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        if level == "minor":
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def _bullet(commit: ConventionalCommit) -> str:
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``.

    The output starts with ``## [version]`` and then one ``###`` section per
    non-empty group, in the order Breaking Changes, Features, Fixes and Other
    Changes.  Entries keep the order of ``messages``.  Each section is followed
    by a blank line and the text ends with a single newline.

    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    an empty ``version``.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    if not version.strip():
        raise ValueError("version must not be empty")
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_commits(messages):
        groups[_section_key(commit)].append(_bullet(commit))

    lines = [f"## [{version.strip()}]", ""]
    for key, title in _SECTIONS:
        if groups[key]:
            lines.append(f"### {title}")
            lines.append("")
            lines.extend(groups[key])
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
