"""Pure, stdlib-only analysis of ``requirements.lock`` lines (variant d28a-053).

``parse_lock_lines`` turns lock-file lines into ``LockEntry`` records. Blank
lines and full-line comments are skipped; inline `` #`` comments are removed.
Malformed records raise ``LockfileParseError`` with the 1-based line number.

The helpers below operate on parsed entries and never touch the filesystem,
network or environment:

- ``find_unpinned`` returns entries that are not pinned with ``==``/``===`` to a
  single concrete version (ranges, wildcards and bare names count as unpinned);
- ``find_duplicates`` returns package names (PEP 503 normalized) that occur more
  than once, with the line numbers of every occurrence;
- ``hash_coverage`` returns the share of entries that carry at least one
  ``--hash=`` option, or ``0.0`` for an empty lock.

Results are always ordered deterministically: input order for entries, line
order for unpinned entries and normalized-name order for duplicate groups.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "DuplicateGroup",
    "LockEntry",
    "LockfileParseError",
    "find_duplicates",
    "find_unpinned",
    "hash_coverage",
    "normalize_name",
    "parse_lock_lines",
]


class LockfileParseError(ValueError):
    """Raised when a requirements.lock line is malformed."""


@dataclass(frozen=True)
class LockEntry:
    """One requirement from a lock file.

    ``version`` is the exact pinned version, or ``None`` when the requirement
    is not pinned to a single version. ``hashes`` holds the ``algo:digest``
    values in input order. ``line`` is the 1-based source line number.
    """

    name: str
    version: Optional[str]
    hashes: tuple[str, ...]
    line: int

    @property
    def is_pinned(self) -> bool:
        return self.version is not None

    @property
    def normalized_name(self) -> str:
        return normalize_name(self.name)


@dataclass(frozen=True)
class DuplicateGroup:
    """A package name that appears on several lines of the lock file."""

    name: str
    lines: tuple[int, ...]


_COMMENT_RE = re.compile(r"\s#.*$")
_HASH_OPT_RE = re.compile(r"(?:^|\s)--hash(?:=(\S*))?(?=\s|$)")
_HASH_VALUE_RE = re.compile(r"[a-z0-9]+:[0-9a-fA-F]+")
_REQ_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?P<spec>[^;]*)(?:;.*)?"
)
_EXACT_PIN_RE = re.compile(r"===?\s*(?P<version>[^\s*,;<>=!~]+)")
_NORMALIZE_RE = re.compile(r"[-_.]+")


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be str, got {type(name).__name__}")
    return _NORMALIZE_RE.sub("-", name).lower()


def _parse_line(text: str, lineno: int) -> LockEntry:
    body = _COMMENT_RE.sub("", " " + text).strip()
    hashes: list[str] = []
    for match in _HASH_OPT_RE.finditer(body):
        value = match.group(1)
        if value is None or not _HASH_VALUE_RE.fullmatch(value):
            raise LockfileParseError(
                f"line {lineno}: malformed --hash option (expected --hash=algo:digest)"
            )
        hashes.append(value)
    requirement = _HASH_OPT_RE.sub(" ", body).strip()
    if " --" in " " + requirement or requirement.startswith("-"):
        raise LockfileParseError(f"line {lineno}: unsupported option in requirement")
    match = _REQ_RE.fullmatch(requirement)
    if match is None:
        raise LockfileParseError(f"line {lineno}: malformed requirement")
    spec = match.group("spec").strip()
    pin = _EXACT_PIN_RE.fullmatch(spec)
    version = pin.group("version") if pin else None
    return LockEntry(
        name=match.group("name"),
        version=version,
        hashes=tuple(hashes),
        line=lineno,
    )


def parse_lock_lines(lines: Iterable[str]) -> tuple[LockEntry, ...]:
    """Parse requirements.lock lines into entries, in input order.

    Raises ``TypeError`` when ``lines`` is a string or an element is not a
    ``str``, and ``LockfileParseError`` for malformed records.
    """
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise TypeError("lines must be an iterable of str, not a single string")
    entries: list[LockEntry] = []
    for lineno, raw in enumerate(lines, start=1):
        if not isinstance(raw, str):
            raise TypeError(f"line {lineno}: expected str, got {type(raw).__name__}")
        if "\n" in raw or "\r" in raw:
            raise LockfileParseError(f"line {lineno}: embedded newline in lock line")
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        entries.append(_parse_line(text, lineno))
    return tuple(entries)


def _check_entries(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise TypeError("entries must be an iterable of LockEntry")
    checked = tuple(entries)
    for entry in checked:
        if not isinstance(entry, LockEntry):
            raise TypeError(f"expected LockEntry, got {type(entry).__name__}")
    return checked


def find_unpinned(entries: Iterable[LockEntry]) -> tuple[LockEntry, ...]:
    """Return entries that are not pinned to one exact version, in line order."""
    checked = _check_entries(entries)
    return tuple(sorted((e for e in checked if not e.is_pinned), key=lambda e: e.line))


def find_duplicates(entries: Iterable[LockEntry]) -> tuple[DuplicateGroup, ...]:
    """Return packages declared more than once, sorted by normalized name."""
    checked = _check_entries(entries)
    lines_by_name: dict[str, list[int]] = {}
    for entry in checked:
        lines_by_name.setdefault(entry.normalized_name, []).append(entry.line)
    return tuple(
        DuplicateGroup(name=name, lines=tuple(lines))
        for name, lines in sorted(lines_by_name.items())
        if len(lines) > 1
    )


def hash_coverage(entries: Iterable[LockEntry]) -> float:
    """Return the ratio of entries with at least one hash, in ``[0.0, 1.0]``.

    An empty lock has no entries to cover and yields ``0.0``.
    """
    checked = _check_entries(entries)
    if not checked:
        return 0.0
    covered = sum(1 for e in checked if e.hashes)
    return covered / len(checked)
