"""Parse semver version ranges and resolve matching release versions.

Pure standard library, deterministic, no I/O.

Supported comparators (whitespace- or comma-separated, combined with AND):

- ``^X.Y.Z``: compatible with X.Y.Z; the upper bound is the next bump of the
  left-most non-zero component (``^1.2.3`` -> ``>=1.2.3 <2.0.0``,
  ``^0.2.3`` -> ``>=0.2.3 <0.3.0``, ``^0.0.3`` -> ``>=0.0.3 <0.0.4``).
  Partial operands ``^X`` and ``^X.Y`` are accepted (``^1.2`` -> ``>=1.2.0 <2.0.0``).
- ``~X.Y.Z``: patch-level changes (``~1.2.3`` -> ``>=1.2.3 <1.3.0``).
  Partial operands ``~X`` and ``~X.Y`` are accepted.
- ``>=X.Y.Z`` and ``<X.Y.Z``: plain bounds on a full version.

Versions follow SemVer 2.0.0 precedence.  Build metadata is parsed and ignored
for ordering and equality.  :func:`resolve_range` and
:func:`matching_versions` only consider release versions (no prerelease), so
results are stable across runs and independent of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, Union

__all__ = [
    "Comparator",
    "SemVer",
    "SemverRange",
    "SemverRangeError",
    "matching_versions",
    "parse_range",
    "parse_version",
    "resolve_range",
]


class SemverRangeError(ValueError):
    """Raised when a version or range string is malformed."""


_NUMERIC = r"0|[1-9][0-9]*"
_PRE_ID = r"(?:" + _NUMERIC + r"|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    r"(?P<major>" + _NUMERIC + r")\.(?P<minor>" + _NUMERIC + r")\.(?P<patch>"
    + _NUMERIC + r")"
    r"(?:-(?P<pre>" + _PRE_ID + r"(?:\." + _PRE_ID + r")*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?",
)
_PARTIAL_RE = re.compile(
    r"(?P<major>" + _NUMERIC + r")(?:\.(?P<minor>" + _NUMERIC + r")"
    r"(?:\.(?P<patch>" + _NUMERIC + r"))?)?"
)
_COMPARATOR_RE = re.compile(r"(?P<op>\^|~|>=|<)(?P<operand>[^\s,]*)")

# Precedence key component for a prerelease identifier list.
_PreKey = tuple[tuple[int, Union[int, str]], ...]


@dataclass(frozen=True, order=False)
class SemVer:
    """A parsed SemVer 2.0.0 version.  Build metadata is ignored for ordering."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise SemverRangeError(f"{name} must be a non-negative int, got {value!r}")

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def _key(self) -> tuple[int, int, int, int, _PreKey]:
        # A release sorts above any prerelease of the same core version.
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        pre: list[tuple[int, Union[int, str]]] = []
        for ident in self.prerelease:
            if ident.isdigit():
                pre.append((0, int(ident)))
            else:
                pre.append((1, ident))
        return (self.major, self.minor, self.patch, 0, tuple(pre))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() >= other._key()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Comparator:
    """A single bound: ``>=`` (inclusive lower) or ``<`` (exclusive upper)."""

    op: Literal[">=", "<"]
    version: SemVer

    def __post_init__(self) -> None:
        if self.op not in (">=", "<"):
            raise SemverRangeError(f"unsupported comparator operator {self.op!r}")
        if not isinstance(self.version, SemVer):
            raise TypeError("Comparator.version must be a SemVer")

    def matches(self, version: SemVer) -> bool:
        if self.op == ">=":
            return version >= self.version
        return version < self.version


@dataclass(frozen=True)
class SemverRange:
    """A conjunction of comparators.  An empty range is rejected by the parser."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not self.comparators:
            raise SemverRangeError("a range needs at least one comparator")

    def contains(self, version: SemVer) -> bool:
        """Return True if ``version`` satisfies every comparator (prereleases included)."""
        if not isinstance(version, SemVer):
            raise TypeError("version must be a SemVer")
        return all(c.matches(version) for c in self.comparators)


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, got {type(value).__name__}")
    return value


def parse_version(text: str) -> SemVer:
    """Parse a full ``MAJOR.MINOR.PATCH[-pre][+build]`` version string strictly."""
    text = _require_str(text, "version")
    if not text:
        raise SemverRangeError("version must not be empty")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverRangeError(f"malformed semver version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


def _parse_partial(operand: str, op: str) -> tuple[int, int | None, int | None]:
    match = _PARTIAL_RE.fullmatch(operand)
    if match is None:
        raise SemverRangeError(f"malformed operand for {op!r}: {operand!r}")
    minor = match.group("minor")
    patch = match.group("patch")
    return (
        int(match.group("major")),
        int(minor) if minor is not None else None,
        int(patch) if patch is not None else None,
    )


def _expand_caret(operand: str) -> tuple[Comparator, Comparator]:
    if _VERSION_RE.fullmatch(operand) is not None:
        lower = parse_version(operand)
        major, minor, patch = lower.major, lower.minor, lower.patch
    else:
        if "-" in operand or "+" in operand:
            raise SemverRangeError(f"partial operand for '^' cannot carry prerelease/build: {operand!r}")
        major, minor, patch = _parse_partial(operand, "^")
        lower = SemVer(major, minor or 0, patch or 0)

    if major > 0 or minor is None:
        upper = SemVer(major + 1, 0, 0)
    elif minor > 0 or patch is None:
        upper = SemVer(0, minor + 1, 0)
    else:
        upper = SemVer(0, 0, patch + 1)
    return Comparator(">=", lower), Comparator("<", upper)


def _expand_tilde(operand: str) -> tuple[Comparator, Comparator]:
    if _VERSION_RE.fullmatch(operand) is not None:
        lower = parse_version(operand)
        minor_given = True
    else:
        if "-" in operand or "+" in operand:
            raise SemverRangeError(f"partial operand for '~' cannot carry prerelease/build: {operand!r}")
        major, minor, patch = _parse_partial(operand, "~")
        lower = SemVer(major, minor or 0, patch or 0)
        minor_given = minor is not None
    if minor_given:
        upper = SemVer(lower.major, lower.minor + 1, 0)
    else:
        upper = SemVer(lower.major + 1, 0, 0)
    return Comparator(">=", lower), Comparator("<", upper)


def parse_range(text: str) -> SemverRange:
    """Parse a range such as ``'>=1.2.0 <2.0.0'`` or ``'^1.2.3'``.

    Raises :class:`SemverRangeError` for empty or malformed ranges and
    :class:`TypeError` for non-string input.
    """
    text = _require_str(text, "range")
    stripped = text.strip()
    if not stripped:
        raise SemverRangeError("range must not be empty")
    comparators: list[Comparator] = []
    tokens: list[str] = []
    for part in stripped.split(","):
        part_tokens = part.split()
        if not part_tokens:
            raise SemverRangeError(f"empty comparator in range {text!r}")
        tokens.extend(part_tokens)
    for token in tokens:
        match = _COMPARATOR_RE.fullmatch(token)
        if match is None:
            raise SemverRangeError(f"malformed comparator {token!r} in range {text!r}")
        op = match.group("op")
        operand = match.group("operand")
        if not operand:
            raise SemverRangeError(f"comparator {op!r} has no version")
        if op == "^":
            comparators.extend(_expand_caret(operand))
        elif op == "~":
            comparators.extend(_expand_tilde(operand))
        else:
            if _VERSION_RE.fullmatch(operand) is None:
                raise SemverRangeError(f"operator {op!r} needs a full version, got {operand!r}")
            comparators.append(Comparator(">=" if op == ">=" else "<", parse_version(operand)))
    return SemverRange(tuple(comparators))


def _coerce_versions(candidates: Iterable[str | SemVer]) -> list[SemVer]:
    if isinstance(candidates, (str, bytes)):
        raise TypeError("candidates must be an iterable of versions, not a single string")
    result: list[SemVer] = []
    for item in candidates:
        if isinstance(item, SemVer):
            result.append(item)
        elif isinstance(item, str):
            result.append(parse_version(item))
        else:
            raise TypeError(f"candidate must be str or SemVer, got {type(item).__name__}")
    return result


def matching_versions(
    range_: SemverRange | str, candidates: Iterable[str | SemVer]
) -> tuple[SemVer, ...]:
    """Return the distinct release versions satisfying ``range_``, ascending.

    Prerelease candidates are ignored.  Duplicates (including differing only
    in build metadata) collapse to one entry, keeping the first occurrence.
    """
    parsed = range_ if isinstance(range_, SemverRange) else parse_range(range_)
    if not isinstance(parsed, SemverRange):
        raise TypeError("range must be a str or SemverRange")
    seen: dict[SemVer, SemVer] = {}
    for version in _coerce_versions(candidates):
        if version.is_prerelease or version in seen:
            continue
        if parsed.contains(version):
            seen[version] = version
    return tuple(sorted(seen.values()))


def resolve_range(
    range_: SemverRange | str, candidates: Iterable[str | SemVer]
) -> SemVer | None:
    """Return the highest release version satisfying ``range_``, or None."""
    matches = matching_versions(range_, candidates)
    return matches[-1] if matches else None
