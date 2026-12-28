"""Validate archive member lists before extraction (variant d28d-054).

``validate_members`` checks a sequence of :class:`TarMember` records against:

* path traversal: absolute paths, Windows drive prefixes and ``..`` components;
* links: ``symlink`` and ``hardlink`` members are refused outright;
* size budgets: each member must be at most ``max_member_size`` bytes and the
  sum of all member sizes must be at most ``max_total_size`` bytes;
* duplicates: a member whose name (ignoring trailing slashes) already appeared
  earlier in the list is reported.

Problems are returned sorted by ``(name, code)`` so results are deterministic.
Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "KINDS",
    "PROBLEM_DUPLICATE",
    "PROBLEM_LINK",
    "PROBLEM_MEMBER_SIZE",
    "PROBLEM_TOTAL_SIZE",
    "PROBLEM_TRAVERSAL",
    "ArchiveReport",
    "MemberProblem",
    "TarManifestError",
    "TarMember",
    "validate_members",
]

KINDS = ("file", "dir", "symlink", "hardlink")
PROBLEM_TRAVERSAL = "traversal"
PROBLEM_LINK = "link"
PROBLEM_MEMBER_SIZE = "member-size"
PROBLEM_TOTAL_SIZE = "total-size"
PROBLEM_DUPLICATE = "duplicate"

ARCHIVE_SCOPE = "<archive>"
_LINK_KINDS = ("symlink", "hardlink")


class TarManifestError(ValueError):
    """Raised when member records or budgets are malformed."""


@dataclass(frozen=True)
class TarMember:
    """One archive member: its path, entry kind and size in bytes."""

    name: str
    kind: str = "file"
    size: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("member name must be a str")
        if not self.name:
            raise TarManifestError("member name must not be empty")
        if "\x00" in self.name:
            raise TarManifestError("member name must not contain NUL characters")
        if not isinstance(self.kind, str):
            raise TypeError("member kind must be a str")
        if self.kind not in KINDS:
            raise TarManifestError(f"member kind must be one of {list(KINDS)}: {self.kind!r}")
        _check_int("member size", self.size)


@dataclass(frozen=True)
class MemberProblem:
    """A single finding; ``name`` is ``<archive>`` for whole-archive findings."""

    name: str
    code: str
    detail: str


@dataclass(frozen=True)
class ArchiveReport:
    """Outcome of validating a member list."""

    problems: tuple[MemberProblem, ...]
    member_count: int
    total_size: int

    @property
    def ok(self) -> bool:
        return not self.problems


def validate_members(
    members: Sequence[TarMember | str],
    *,
    max_member_size: int,
    max_total_size: int,
) -> ArchiveReport:
    """Validate ``members`` against the size budgets and structural rules.

    Each item is either a :class:`TarMember` or a plain member path string,
    which is treated as a regular file of size 0.
    """
    if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
        raise TypeError("members must be a sequence of member paths or TarMember records")
    _check_int("max_member_size", max_member_size)
    _check_int("max_total_size", max_total_size)
    records: list[TarMember] = []
    for item in members:
        if isinstance(item, TarMember):
            records.append(item)
        elif isinstance(item, str):
            records.append(TarMember(item))
        else:
            raise TypeError("members must contain only member path strings or TarMember records")
    members = records

    problems: list[MemberProblem] = []
    seen: set[str] = set()
    total = 0
    for member in members:
        total += member.size
        if _is_traversal(member.name):
            problems.append(
                MemberProblem(member.name, PROBLEM_TRAVERSAL, "path escapes the extraction root")
            )
        if member.kind in _LINK_KINDS:
            problems.append(
                MemberProblem(member.name, PROBLEM_LINK, f"{member.kind} members are refused")
            )
        if member.size > max_member_size:
            problems.append(
                MemberProblem(
                    member.name,
                    PROBLEM_MEMBER_SIZE,
                    f"{member.size} bytes exceeds the member budget of {max_member_size}",
                )
            )
        key = member.name.rstrip("/")
        if key in seen:
            problems.append(MemberProblem(member.name, PROBLEM_DUPLICATE, "name appears more than once"))
        seen.add(key)
    if total > max_total_size:
        problems.append(
            MemberProblem(
                ARCHIVE_SCOPE,
                PROBLEM_TOTAL_SIZE,
                f"{total} bytes exceeds the total budget of {max_total_size}",
            )
        )
    ordered = tuple(sorted(problems, key=lambda p: (p.name, p.code)))
    return ArchiveReport(problems=ordered, member_count=len(members), total_size=total)


def _is_traversal(name: str) -> bool:
    if name.startswith(("/", "\\")):
        return True
    if len(name) >= 2 and name[0].isalpha() and name[1] == ":":
        return True
    return ".." in name.replace("\\", "/").split("/")


def _check_int(label: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int")
    if value < 0:
        raise TarManifestError(f"{label} must not be negative: {value}")
