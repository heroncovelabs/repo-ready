"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns one commit message into a :class:`ParsedCommit`
(type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
subject and footers).  Messages that do not follow the Conventional Commits
header grammar are still returned, with ``conventional=False``, so they can
be listed in release notes without affecting the version.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base version
and a list of commit messages:

- breaking change: ``major`` bump (reset minor and patch);
- ``feat``: ``minor`` bump (reset patch);
- ``fix``: ``patch`` bump;
- anything else: no bump.

Pre-1.0 rules (base major is ``0``): the minor slot acts as the major slot,
so a breaking change bumps ``0.y.z`` to ``0.(y+1).0``, a ``feat`` bumps the
patch slot (``0.y.(z+1)``) and a ``fix`` bumps the patch slot as well.

``render_release_notes`` renders grouped Markdown with the sections
*Breaking changes*, *Features*, *Fixes* and *Other changes*, in that order.
Output is deterministic: entries inside a section are sorted, and the same
input always yields the same text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "parse_version",
    "bump_kind",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<key>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]+| #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")
_BREAKING_KEYS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_BUMP_ORDER = {"none": 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are lower-cased type and the raw scope text (or
    ``None``).  For non-conventional messages ``type`` is ``None``,
    ``conventional`` is ``False`` and ``description`` is the first line.
    ``footers`` is a tuple of ``(key, value)`` pairs in document order.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    description: str
    body: str
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    breaking: bool = False
    breaking_description: str | None = None


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` if ``message`` is not a string.  A message whose
    first line is not a Conventional Commits header (or has an empty
    description) is returned as a non-conventional commit.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    lines = message.replace("\r\n", "\n").split("\n")
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            description=header,
            body="\n".join(lines[1:]).strip("\n"),
        )

    body_lines: list[str] = []
    footers: list[list[str]] = []
    in_footer = False
    prev_blank = False
    for line in lines[1:]:
        footer = _FOOTER_RE.match(line)
        if footer is not None and (prev_blank or in_footer):
            in_footer = True
            footers.append([footer.group("key"), footer.group("value").strip()])
        elif in_footer:
            if line.strip():
                footers[-1][1] = (footers[-1][1] + "\n" + line.strip()).strip()
        else:
            body_lines.append(line)
        prev_blank = not line.strip()

    footer_pairs = tuple((key, value) for key, value in footers)
    breaking_values = [value for key, value in footer_pairs if key in _BREAKING_KEYS]
    breaking = match.group("bang") is not None or bool(breaking_values)
    breaking_description = breaking_values[0] if breaking_values else None
    if breaking and breaking_description is None:
        breaking_description = match.group("description")

    scope = match.group("scope")
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        description=match.group("description").strip(),
        body="\n".join(body_lines).strip("\n"),
        footers=footer_pairs,
        breaking=breaking,
        breaking_description=breaking_description,
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse every message in ``messages`` (order preserved).

    Raises :class:`TypeError` if ``messages`` is not iterable of strings.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not a str")
    return [parse_commit(message) for message in messages]


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional leading ``v``) into integers.

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for
    anything that is not a plain numeric three-part version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def bump_kind(commits: Iterable[ParsedCommit | str]) -> str:
    """Return the highest bump required by ``commits``.

    One of ``"major"``, ``"minor"``, ``"patch"`` or ``"none"``.  Strings are
    parsed with :func:`parse_commit`.  Breaking changes are ``major``,
    ``feat`` is ``minor``, ``fix`` is ``patch``; everything else is ``none``.
    """
    best = "none"
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        if not isinstance(commit, ParsedCommit):
            raise TypeError("commits must contain str or ParsedCommit values")
        if not commit.conventional:
            kind = "none"
        elif commit.breaking:
            kind = "major"
        elif commit.type == "feat":
            kind = "minor"
        elif commit.type == "fix":
            kind = "patch"
        else:
            kind = "none"
        if _BUMP_ORDER[kind] > _BUMP_ORDER[best]:
            best = kind
    return best


def next_version(base_version: str, commits: Iterable[ParsedCommit | str]) -> str:
    """Compute the next version after ``base_version`` for ``commits``.

    Returns ``base_version`` normalised to ``MAJOR.MINOR.PATCH`` when no
    commit requires a bump.  For a base ``>= 1.0.0``:

    - breaking change: ``(M+1).0.0``;
    - ``feat``: ``M.(m+1).0``;
    - ``fix``: ``M.m.(p+1)``.

    For a pre-1.0 base (``0.m.p``) the minor slot is the breaking slot:

    - breaking change: ``0.(m+1).0``;
    - ``feat`` or ``fix``: ``0.m.(p+1)``.

    Raises :class:`TypeError`/:class:`ValueError` on malformed input.
    """
    major, minor, patch = parse_version(base_version)
    kind = bump_kind(commits)
    if kind == "none":
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if kind == "major":
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if kind == "major":
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


_SECTIONS = (
    ("Breaking changes", "breaking"),
    ("Features", "feat"),
    ("Fixes", "fix"),
    ("Other changes", "other"),
)


def _section_key(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def _entry(commit: ParsedCommit) -> str:
    text = commit.description if commit.conventional else commit.raw.split("\n", 1)[0].strip()
    if commit.conventional and commit.breaking and commit.breaking_description:
        if commit.breaking_description != commit.description:
            text = f"{text} ({commit.breaking_description})"
    if commit.conventional and commit.scope:
        text = f"**{commit.scope}**: {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[ParsedCommit | str]
) -> str:
    """Render grouped Markdown release notes for ``version``.

    The heading is ``## [version]``.  Sections appear in the order *Breaking
    changes*, *Features*, *Fixes*, *Other changes*; empty sections are
    omitted.  Entries within a section are sorted so the output is
    deterministic.  Non-conventional commits go to *Other changes*.  A
    breaking change appears only under *Breaking changes*.  Returns the text
    with a trailing newline.

    Raises :class:`TypeError` for a non-string version and :class:`ValueError`
    for an empty version or one that is not ``MAJOR.MINOR.PATCH``.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    if not version.strip():
        raise ValueError("version must not be empty")
    parse_version(version)
    groups: dict[str, list[str]] = {key: [] for _, key in _SECTIONS}
    for item in commits:
        commit = parse_commit(item) if isinstance(item, str) else item
        if not isinstance(commit, ParsedCommit):
            raise TypeError("commits must contain str or ParsedCommit values")
        groups[_section_key(commit)].append(_entry(commit))

    lines = [f"## [{version.strip()}]", ""]
    for title, key in _SECTIONS:
        entries = sorted(groups[key])
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(entries)
        lines.append("")
    if len(lines) == 2:
        lines.append("No notable changes.")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
