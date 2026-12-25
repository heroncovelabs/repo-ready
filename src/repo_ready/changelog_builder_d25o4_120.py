"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
1.0.0 <https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information.  A change is
breaking when the header carries ``!`` before the colon or when the trailing
footer block contains a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer.  Messages that do not follow the convention are still accepted; they
are reported with ``conventional=False`` and their first line as subject.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR, ``feat`` bumps MINOR, ``fix``/``perf`` bump
  PATCH, and anything else leaves the version unchanged;
- while MAJOR is ``0`` the public API is not considered stable, so every bump
  shifts one level down: a breaking change bumps MINOR and ``feat`` bumps
  PATCH.  Reaching ``1.0.0`` is a deliberate decision, never automatic.

``render_release_notes`` renders Markdown grouped into "Breaking Changes",
"Features", "Bug Fixes" and "Other Changes", in that order.  Each commit is
listed in exactly one group and entries within a group are sorted, so the
output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit ``message`` into a :class:`ConventionalCommit`.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is blank.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None, scope=None, subject=header, conventional=False
        )

    scope = match.group("scope")
    footer = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=match.group("breaking") is not None or footer is not None,
        breaking_description=footer or None,
    )


def next_version(
    base_version: str, commits: Iterable[str | ConventionalCommit]
) -> str:
    """Return the version following ``base_version`` given ``commits``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix;
    the result never has the prefix.  When no commit warrants a release the
    base version is returned unchanged.

    Raises :class:`ValueError` if ``base_version`` is not a plain version.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match[name]) for name in ("major", "minor", "patch"))

    parsed = _parse_all(commits)
    if any(commit.breaking for commit in parsed):
        level = "major"
    elif any(commit.type == "feat" for commit in parsed):
        level = "minor"
    elif any(commit.type in _PATCH_TYPES for commit in parsed):
        level = "patch"
    else:
        return f"{major}.{minor}.{patch}"

    if major == 0:
        level = {"major": "minor", "minor": "patch", "patch": "patch"}[level]
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    *,
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    The heading is ``## <version>`` (followed by `` - <date>`` when ``date``
    is given).  Empty groups are omitted; with no commits at all the body is
    ``No changes.``.  The result always ends with a single newline.
    """
    groups: dict[str, list[str]] = {section: [] for section in _SECTIONS}
    for commit in _parse_all(commits):
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            groups["Breaking Changes"].append(_entry(commit.scope, text))
        elif commit.type == "feat":
            groups["Features"].append(_entry(commit.scope, commit.subject))
        elif commit.type == "fix":
            groups["Bug Fixes"].append(_entry(commit.scope, commit.subject))
        else:
            text = commit.subject
            if commit.type is not None:
                text = f"{commit.type}: {text}"
            groups["Other Changes"].append(_entry(commit.scope, text))

    heading = f"## {version}" if date is None else f"## {version} - {date}"
    blocks = [heading]
    for section, entries in groups.items():
        if entries:
            bullets = "\n".join(f"- {entry}" for entry in sorted(entries))
            blocks.append(f"### {section}\n\n{bullets}")
    if len(blocks) == 1:
        blocks.append("No changes.")
    return "\n\n".join(blocks) + "\n"


def _parse_all(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` text from the trailing footer block.

    The footer block is the last blank-line separated paragraph of the body,
    provided it starts with a footer token.  A footer value continues over
    following lines until the next footer token.
    """
    paragraph: list[str] = []
    for line in reversed(body_lines):
        if not line.strip():
            if paragraph:
                break
            continue
        paragraph.insert(0, line.rstrip())
    if not paragraph or _FOOTER_RE.match(paragraph[0]) is None:
        return None

    footers: list[tuple[str, list[str]]] = []
    for line in paragraph:
        match = _FOOTER_RE.match(line)
        if match is not None:
            footers.append((match.group("token"), [match.group("value").strip()]))
        else:
            footers[-1][1].append(line.strip())
    for token, value in footers:
        if token in _BREAKING_TOKENS:
            return " ".join(part for part in value if part)
    return None


def _entry(scope: str | None, text: str) -> str:
    return f"**{scope}:** {text}" if scope else text
