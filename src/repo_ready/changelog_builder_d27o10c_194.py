"""Conventional Commits parsing, SemVer next-version, and release notes.

* :func:`parse_commit_message` parses a full commit message (subject, body and
  footers) into a :class:`ConventionalCommit`, or returns ``None`` when the
  subject is not a Conventional Commit.
* :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a list of commit messages, including the pre-1.0 (``0.x``)
  rules.
* :func:`render_release_notes` renders deterministic, grouped Markdown release
  notes ordered as Breaking Changes, Features, Fixes, and Other Changes.

Pure standard library and deterministic: the same inputs always give the same
output.

Version rules
-------------
For a stable base (``>= 1.0.0``):

* any breaking change bumps the major version and resets minor and patch;
* otherwise a ``feat`` bumps the minor version and resets patch;
* otherwise any other commit (fix, chore, non-conventional, ...) bumps patch.

For a pre-1.0 base (``0.y.z``):

* any breaking change bumps the minor version (``0.y.z`` -> ``0.(y+1).0``);
* otherwise any commit (feat, fix, chore, non-conventional, ...) bumps patch
  (``0.y.z`` -> ``0.y.(z+1)``).

With no commits the base version is returned unchanged.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "BREAKING_GROUP",
    "FEATURE_GROUP",
    "FIX_GROUP",
    "OTHER_GROUP",
    "GROUP_ORDER",
    "parse_commit_message",
    "next_version",
    "render_release_notes",
]

BREAKING_GROUP = "Breaking Changes"
FEATURE_GROUP = "Features"
FIX_GROUP = "Fixes"
OTHER_GROUP = "Other Changes"
GROUP_ORDER = (BREAKING_GROUP, FEATURE_GROUP, FIX_GROUP, OTHER_GROUP)

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
# Footer: ``Token: value`` or ``Token #value``. The token is ``BREAKING CHANGE``
# (with a space), ``BREAKING-CHANGE``, or a word with optional ``-`` separators.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)"
    r"(?::[ \t]*| #)(?P<value>.*)$"
)
_BREAKING_TOKEN_RE = re.compile(r"^BREAKING[ -]CHANGE$")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message.

    ``type`` is lower-cased, ``scope`` is ``None`` when absent or empty,
    ``breaking`` is true for a ``!`` marker or a ``BREAKING CHANGE`` /
    ``BREAKING-CHANGE`` footer, and ``breaking_notes`` holds the value of each
    breaking-change footer. ``footers`` holds every ``(token, value)`` pair.
    """

    type: str
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()
    body: str = ""
    footers: tuple[tuple[str, str], ...] = ()

    @property
    def group(self) -> str:
        """Return the release-notes group title for this commit."""
        if self.breaking:
            return BREAKING_GROUP
        if self.type == "feat":
            return FEATURE_GROUP
        if self.type == "fix":
            return FIX_GROUP
        return OTHER_GROUP


def parse_commit_message(message: str) -> ConventionalCommit | None:
    """Parse a full commit ``message`` as a Conventional Commit.

    Returns ``None`` when the first line is not ``type(scope)!: subject``
    (for example ``Merge branch 'x'`` or ``Update README``). Raises
    ``TypeError`` if ``message`` is not a string.

    The footers are the trailing paragraph made only of ``Token: value`` or
    ``Token #value`` lines; indented lines continue the previous footer value.
    Everything before that paragraph is the body.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None
    scope = (match.group("scope") or "").strip() or None
    body_lines, footers = _split_body_and_footers(lines[1:])
    breaking_notes = tuple(value for token, value in footers if _BREAKING_TOKEN_RE.match(token))
    return ConventionalCommit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=scope,
        breaking=match.group("bang") is not None or bool(breaking_notes),
        breaking_notes=breaking_notes,
        body="\n".join(body_lines).strip("\n"),
        footers=footers,
    )


def _split_body_and_footers(
    lines: Sequence[str],
) -> tuple[list[str], tuple[tuple[str, str], ...]]:
    """Split the lines after the header into ``(body_lines, footers)``."""
    end = len(lines)
    while end > 0 and not lines[end - 1].strip():
        end -= 1
    start = end
    while start > 0 and lines[start - 1].strip():
        start -= 1
    # The footers are the last paragraph (blank-line separated from the body).
    paragraph = list(lines[start:end])
    if not paragraph or _FOOTER_RE.match(paragraph[0]) is None:
        return list(lines[:end]), ()

    footers: list[tuple[str, str]] = []
    for line in paragraph:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            footers.append((footer.group("token"), footer.group("value").strip()))
        elif line[:1] in (" ", "\t") and footers:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
        else:
            # Not a footer paragraph after all: the whole tail is body text.
            return list(lines[:end]), ()
    return list(lines[:start]), tuple(footers)


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional leading
    ``v``. ``messages`` are full commit messages; every message counts as a
    change, and a Conventional Commit marks breaking changes and features.
    Bump rules are described in the module docstring.

    Raises ``ValueError`` for an invalid base version and ``TypeError`` for a
    non-string message.
    """
    match = _VERSION_RE.match(base_version.strip()) if isinstance(base_version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    parsed = [_parse_checked(message) for message in messages]
    if not parsed:
        return f"{major}.{minor}.{patch}"
    breaking = any(commit is not None and commit.breaking for commit in parsed)
    feature = any(commit is not None and commit.type == "feat" for commit in parsed)
    if major == 0:
        # Pre-1.0: breaking changes bump the minor version; everything else
        # (features included) bumps the patch version.
        if breaking:
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if breaking:
        return f"{major + 1}.0.0"
    if feature:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(
    version: str, date_iso: str, messages: Iterable[str]
) -> str:
    """Render Markdown release notes for ``version`` released on ``date_iso``.

    Entries are grouped as Breaking Changes, Features, Fixes, and Other Changes
    (empty groups are omitted) and keep their input order within a group. A
    Conventional Commit renders as ``- **scope:** subject``; a non-conventional
    message renders as its first line, verbatim. Breaking changes list each
    footer note beneath the entry. Raises ``ValueError`` for a blank version or
    a date that is not a real ``YYYY-MM-DD``, and ``TypeError`` for a
    non-string message.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    if not isinstance(date_iso, str) or not _DATE_RE.match(date_iso.strip()):
        raise ValueError(f"not an ISO date (YYYY-MM-DD): {date_iso!r}")
    try:
        date = datetime.date.fromisoformat(date_iso.strip())
    except ValueError:
        raise ValueError(f"not an ISO date (YYYY-MM-DD): {date_iso!r}") from None

    grouped: dict[str, list[str]] = {title: [] for title in GROUP_ORDER}
    for message in messages:
        commit = _parse_checked(message)
        if commit is None:
            first_line = _one_line(message.strip().split("\n", 1)[0]) if message.strip() else ""
            grouped[OTHER_GROUP].append(f"- {first_line or '(empty commit message)'}")
            continue
        grouped[commit.group].append(_render_entry(commit))
        if commit.breaking:
            grouped[BREAKING_GROUP].extend(f"  - BREAKING: {_one_line(note)}" for note in commit.breaking_notes)

    lines = [f"## [{_one_line(version)}] - {date.isoformat()}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in GROUP_ORDER:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""] + grouped[title] + [""]
    return "\n".join(lines).rstrip("\n") + "\n"


def _parse_checked(message: object) -> ConventionalCommit | None:
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    return parse_commit_message(message)


def _render_entry(commit: ConventionalCommit) -> str:
    subject = _one_line(commit.subject)
    if commit.scope:
        return f"- **{_one_line(commit.scope)}:** {subject}"
    return f"- {subject}"


def _one_line(text: str) -> str:
    return " ".join(text.split())
