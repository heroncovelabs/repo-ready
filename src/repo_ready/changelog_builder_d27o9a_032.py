"""Conventional Commits parsing and deterministic SemVer release builder.

Pure standard library.

- :func:`parse_commit` parses one commit message into a
  :class:`ConventionalCommit`: ``type``, optional ``scope``, the ``!``
  breaking marker, the ``subject``, and ``BREAKING CHANGE`` /
  ``BREAKING-CHANGE`` footers. Messages that do not follow the convention are
  returned with ``conventional=False`` and ``type=None``; they never raise.
- :func:`bump_level` and :func:`next_version` compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a commit list. Pre-1.0 rules
  apply while the major version is ``0``: breaking changes bump the minor
  version, features and fixes bump the patch version, and the version never
  jumps to ``1.0.0`` automatically.
- :func:`render_release_notes` renders grouped Markdown release notes. Sections
  appear in this order: breaking changes, features, bug fixes, other changes.
  Each commit appears once, in its first matching section, in input order.

Nothing reads the clock or the environment, so identical inputs always produce
identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

# ``type(scope)!: subject``; the scope may be empty, e.g. ``fix(): x``.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
# A footer line: ``Token: value`` or ``Token #value``. Footer tokens use ``-``
# for spaces, except ``BREAKING CHANGE`` which may also use a space.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]?|[ \t]+#)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_CORE_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

# Commit types that trigger a release, and the bump each one requests.
_BUMP_FOR_TYPE = {"feat": "minor", "fix": "patch", "perf": "patch", "revert": "patch"}
_BUMP_ORDER = {"patch": 1, "minor": 2, "major": 3}

# Release-note sections, in rendering order.
_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Bug Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (_SECTION_BREAKING, _SECTION_FEATURES, _SECTION_FIXES, _SECTION_OTHER)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased. ``subject`` is the description after ``: `` for a
    conventional commit, or the first line of the message otherwise.
    ``breaking`` is true for a ``!`` marker or a breaking footer.
    ``breaking_description`` is the text of the breaking footer, if any.
    ``footers`` maps each footer token (as written) to its value(s).
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    footers: dict[str, list[str]] = field(default_factory=dict)


def _split_footers(lines: Sequence[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Split message lines (after the header) into body lines and footers.

    The footer block is the trailing run of lines that starts after a blank
    line with a footer token. It may contain other footer tokens and
    continuation lines, but no blank lines. Anything else stays in the body.
    """
    for start in range(1, len(lines)):
        if lines[start - 1].strip() != "" or not _FOOTER_RE.match(lines[start]):
            continue
        block = lines[start:]
        if any(line.strip() == "" for line in block):
            continue
        footers: dict[str, list[str]] = {}
        current: str | None = None
        for line in block:
            match = _FOOTER_RE.match(line)
            if match:
                current = match.group("token")
                footers.setdefault(current, []).append(match.group("value").strip())
            else:
                # Continuation of the previous footer value.
                footers[current][-1] = (footers[current][-1] + "\n" + line.strip()).strip()
        return list(lines[: start - 1]), footers
    return list(lines), {}


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`.

    Leading and trailing blank lines are ignored. A message that does not
    match ``type(scope)!: subject`` is non-conventional: ``type`` and ``scope``
    are ``None``, ``subject`` is the first line, and it is breaking only when
    it has a ``BREAKING CHANGE`` footer.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()

    body_lines, footers = _split_footers(lines[1:])
    breaking_values = [
        value for token, values in footers.items() if token in _BREAKING_TOKENS for value in values
    ]
    breaking_description = breaking_values[0] if breaking_values else None
    body = "\n".join(body_lines).strip("\n")

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=breaking_description is not None,
            breaking_description=breaking_description,
            body=body,
            footers=footers,
        )

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
        footers=footers,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional ``v`` prefix) into a tuple.

    Pre-release and build metadata are rejected, because the bump rules here
    have no defined meaning for them.
    """
    if not isinstance(version, str):
        raise ValueError(f"invalid base version: {version!r}")
    match = _SEMVER_CORE_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r}")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def bump_level(commits: Iterable[ConventionalCommit | str]) -> str | None:
    """Return the highest bump requested by ``commits``.

    Returns ``"major"`` if any commit is breaking, ``"minor"`` for a feature,
    ``"patch"`` for a fix/perf/revert, and ``None`` when nothing releasable is
    present. Non-conventional and other-type commits do not trigger a release.
    Strings are parsed with :func:`parse_commit`.
    """
    best: str | None = None
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        level: str | None = None
        if commit.breaking:
            level = "major"
        elif commit.type is not None:
            level = _BUMP_FOR_TYPE.get(commit.type)
        if level is not None and (
            best is None or _BUMP_ORDER[level] > _BUMP_ORDER[best]
        ):
            best = level
    return best


def next_version(base: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Return the next version after ``base`` for ``commits``.

    With no releasable commits the base version is returned unchanged. While
    the base major version is ``0`` (pre-1.0):

    - a breaking change bumps the minor version and resets the patch version;
    - a feature or fix bumps the patch version;
    - the version never becomes ``1.0.0`` automatically.

    From ``1.0.0`` on, the standard rules apply: breaking bumps the major,
    features bump the minor, and fixes bump the patch.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits)
    if level is None:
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


def _entry(commit: ConventionalCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return _SECTION_BREAKING
    if commit.type == "feat":
        return _SECTION_FEATURES
    if commit.type in ("fix", "perf", "revert"):
        return _SECTION_FIXES
    return _SECTION_OTHER


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit | str],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version``.

    The heading is ``## [version]``, with ``- date`` appended when ``date`` is
    given (the caller supplies it, so output stays deterministic). Each
    non-empty section gets a ``###`` heading. Breaking entries show the footer
    text when one is present. Sections appear in this order: breaking changes,
    features, bug fixes, other changes. Within a section, commits keep their
    input order.
    """
    grouped: dict[str, list[str]] = {name: [] for name in _SECTION_ORDER}
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        section = _section_for(commit)
        line = _entry(commit)
        if commit.breaking and commit.breaking_description:
            line += f" ({commit.breaking_description})"
        grouped[section].append(line)

    heading = f"## [{version}]"
    if date:
        heading += f" - {date}"
    out = [heading, ""]
    for name in _SECTION_ORDER:
        entries = grouped[name]
        if not entries:
            continue
        out.append(f"### {name}")
        out.append("")
        out.extend(entries)
        out.append("")
    if len(out) == 2:
        out.append("No notable changes.")
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
