"""Parse semver version ranges and resolve matching release versions.

Pure standard library (variant d28b-171).

Versions follow the semver 2.0.0 grammar ``MAJOR.MINOR.PATCH[-PRE][+BUILD]``.
Leading ``v`` and surrounding text are rejected.

Ranges are whitespace- or comma-separated comparators that must all hold
(logical AND).  Supported comparators:

- ``^X.Y.Z``: ``>=X.Y.Z`` and below the next increment of the left-most
  non-zero component (``^1.2.3`` is ``<2.0.0``, ``^0.2.3`` is ``<0.3.0``,
  ``^0.0.3`` is ``<0.0.4``).  ``^X`` and ``^X.Y`` are accepted as partials.
- ``~X.Y.Z``: ``>=X.Y.Z`` and ``<X.(Y+1).0``.  ``~X`` and ``~X.Y`` are
  accepted as partials (``~X`` is ``<(X+1).0.0``).
- ``>=``, ``>``, ``<=``, ``<``, ``=`` and a bare version (exact match) take
  full versions only.

Matching follows the npm rule for prereleases: a prerelease version can only
match when a comparator names a prerelease on the same ``MAJOR.MINOR.PATCH``.
By default candidates that are prereleases are ignored entirely.

Invalid input raises :class:`SemverRangeError`, a :class:`ValueError`.
Wrong argument types raise :class:`TypeError`.  Results are sorted by semver
precedence, with build metadata as the tie-breaker, so output is
deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "Comparator",
    "SemVer",
    "SemverRange",
    "SemverRangeError",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "resolve_range",
    "satisfies",
]


class SemverRangeError(ValueError):
    """Raised when a version or range string is malformed."""


_IDENT = r"[0-9A-Za-z-]+"
_NUM = r"0|[1-9][0-9]*"
_SEMVER_RE = re.compile(
    rf"({_NUM})\.({_NUM})\.({_NUM})"
    rf"(?:-({_IDENT}(?:\.{_IDENT})*))?"
    rf"(?:\+({_IDENT}(?:\.{_IDENT})*))?",
    re.ASCII,
)
_PARTIAL_RE = re.compile(rf"({_NUM})(?:\.({_NUM}))?", re.ASCII)
_PRE_IDENT_RE = re.compile(_IDENT, re.ASCII)
_BUILD_IDENT_RE = re.compile(_IDENT, re.ASCII)
_NUMERIC_RE = re.compile(r"[0-9]+", re.ASCII)
_OPERATORS = (">=", "<=", "^", "~", ">", "<", "=")


@dataclass(frozen=True)
class SemVer:
    """A parsed semver version.  Compare with :meth:`sort_key`."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, value in (
            ("major", self.major),
            ("minor", self.minor),
            ("patch", self.patch),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise SemverRangeError(f"{name} must be non-negative, got {value}")
        _check_identifiers("prerelease", self.prerelease, _PRE_IDENT_RE, numeric_no_zero=True)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE, numeric_no_zero=False)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Key ordering versions by semver precedence (build ignored)."""
        if self.prerelease:
            pre: tuple = (0, tuple(_identifier_key(p) for p in self.prerelease))
        else:
            pre = (1,)
        return (self.major, self.minor, self.patch, pre)

    def sort_key(self) -> tuple:
        """Total order: precedence, then build metadata as a tie-breaker."""
        return (self.precedence_key(), self.build)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Comparator:
    """A single primitive comparison: ``operator`` against ``version``."""

    operator: str
    version: SemVer

    def __post_init__(self) -> None:
        if type(self.operator) is not str:
            raise TypeError("operator must be a str")
        if self.operator not in (">=", ">", "<=", "<", "="):
            raise SemverRangeError(f"unsupported comparator operator: {self.operator!r}")
        if type(self.version) is not SemVer:
            raise TypeError("version must be a SemVer")

    def matches(self, version: SemVer) -> bool:
        key = version.precedence_key()
        bound = self.version.precedence_key()
        if self.operator == ">=":
            return key >= bound
        if self.operator == ">":
            return key > bound
        if self.operator == "<=":
            return key <= bound
        if self.operator == "<":
            return key < bound
        return key == bound


@dataclass(frozen=True)
class SemverRange:
    """A conjunction of primitive comparators, as produced by :func:`parse_range`."""

    text: str
    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if type(self.text) is not str:
            raise TypeError("text must be a str")
        if type(self.comparators) is not tuple:
            raise TypeError("comparators must be a tuple")
        if not self.comparators:
            raise SemverRangeError("comparators must not be empty")
        for comparator in self.comparators:
            if type(comparator) is not Comparator:
                raise TypeError("comparators must contain only Comparator objects")

    def matches(self, version: SemVer, *, include_prereleases: bool = False) -> bool:
        """Return True when ``version`` satisfies every comparator."""
        if type(version) is not SemVer:
            raise TypeError("version must be a SemVer")
        if version.is_prerelease:
            if not include_prereleases:
                return False
            if not any(
                c.version.is_prerelease and c.version.core() == version.core()
                for c in self.comparators
            ):
                return False
        return all(c.matches(version) for c in self.comparators)


VersionLike = Union[str, SemVer]
RangeLike = Union[str, SemverRange]


def _identifier_key(identifier: str) -> tuple:
    if _NUMERIC_RE.fullmatch(identifier):
        return (0, int(identifier), "")
    return (1, 0, identifier)


def _check_identifiers(
    name: str, values: object, pattern: re.Pattern[str], *, numeric_no_zero: bool
) -> None:
    if type(values) is not tuple:
        raise TypeError(f"{name} must be a tuple of str")
    for item in values:
        if type(item) is not str:
            raise TypeError(f"{name} identifiers must be str")
        if not pattern.fullmatch(item):
            raise SemverRangeError(f"invalid {name} identifier: {item!r}")
        if numeric_no_zero and _NUMERIC_RE.fullmatch(item) and len(item) > 1 and item[0] == "0":
            raise SemverRangeError(f"numeric {name} identifier has leading zero: {item!r}")


def _split_version(text: str) -> SemVer:
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemverRangeError(f"malformed semver version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return SemVer(
        int(major),
        int(minor),
        int(patch),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def parse_version(value: str) -> SemVer:
    """Parse a full semver version string such as ``"1.2.3-rc.1+build.5"``."""
    if type(value) is not str:
        raise TypeError(f"version must be a str, not {type(value).__name__}")
    try:
        return _split_version(value)
    except ValueError as exc:  # includes int() digit-limit errors
        if isinstance(exc, SemverRangeError):
            raise
        raise SemverRangeError(f"malformed semver version: {value!r}") from exc


def _coerce_version(value: VersionLike) -> SemVer:
    if type(value) is SemVer:
        return value
    if type(value) is str:
        return parse_version(value)
    raise TypeError(f"expected str or SemVer, not {type(value).__name__}")


def _expand_caret(body: str, token: str) -> tuple[SemVer, SemVer]:
    full = _try_full(body)
    if full is not None:
        if full.major > 0:
            upper = SemVer(full.major + 1, 0, 0)
        elif full.minor > 0:
            upper = SemVer(0, full.minor + 1, 0)
        else:
            upper = SemVer(0, 0, full.patch + 1)
        return full, upper
    major, minor = _parse_partial(body, token)
    if major > 0 or minor is None:
        return SemVer(major, minor or 0, 0), SemVer(major + 1, 0, 0)
    return SemVer(0, minor, 0), SemVer(0, minor + 1, 0)


def _expand_tilde(body: str, token: str) -> tuple[SemVer, SemVer]:
    full = _try_full(body)
    if full is not None:
        return full, SemVer(full.major, full.minor + 1, 0)
    major, minor = _parse_partial(body, token)
    if minor is None:
        return SemVer(major, 0, 0), SemVer(major + 1, 0, 0)
    return SemVer(major, minor, 0), SemVer(major, minor + 1, 0)


def _try_full(body: str) -> SemVer | None:
    if _SEMVER_RE.fullmatch(body) is None:
        return None
    return _split_version(body)


def _parse_partial(body: str, token: str) -> tuple[int, int | None]:
    match = _PARTIAL_RE.fullmatch(body)
    if match is None:
        raise SemverRangeError(f"malformed comparator: {token!r}")
    major, minor = match.groups()
    return int(major), (int(minor) if minor is not None else None)


def _parse_token(token: str) -> tuple[Comparator, ...]:
    op = next((o for o in _OPERATORS if token.startswith(o)), "")
    body = token[len(op):]
    if op in ("^", "~"):
        if not body:
            raise SemverRangeError(f"comparator {token!r} has no version")
        expand = _expand_caret if op == "^" else _expand_tilde
        lower, upper = expand(body, token)
        return (Comparator(">=", lower), Comparator("<", upper))
    if not body:
        raise SemverRangeError(f"comparator {token!r} has no version")
    full = _try_full(body)
    if full is None:
        raise SemverRangeError(f"comparator {token!r} needs a full MAJOR.MINOR.PATCH version")
    return (Comparator(op or "=", full),)


def parse_range(text: str) -> SemverRange:
    """Parse a range such as ``"^1.2.3"``, ``">=1.0.0 <2.0.0"`` or ``"~1.2"``."""
    if type(text) is not str:
        raise TypeError(f"range must be a str, not {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise SemverRangeError("range must not be empty")
    parts: list[str] = []
    for piece in stripped.split(","):
        words = piece.split()
        if not words:
            raise SemverRangeError("empty comparator")
        parts.extend(words)
    comparators: list[Comparator] = []
    i = 0
    while i < len(parts):
        token = parts[i]
        if token in _OPERATORS:
            if i + 1 >= len(parts):
                raise SemverRangeError(f"operator {token!r} has no version")
            following = parts[i + 1]
            if following[:1] in ("<", ">", "=", "^", "~") or not following:
                raise SemverRangeError(f"operator {token!r} is followed by another operator")
            token = token + following
            i += 2
        else:
            i += 1
        if not token:
            raise SemverRangeError("empty comparator")
        comparators.extend(_parse_token(token))
    return SemverRange(text=stripped, comparators=tuple(comparators))


def _coerce_range(value: RangeLike) -> SemverRange:
    if type(value) is SemverRange:
        return value
    if type(value) is str:
        return parse_range(value)
    raise TypeError(f"expected str or SemverRange, not {type(value).__name__}")


def _check_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, not {type(value).__name__}")
    return value


def satisfies(version: VersionLike, range_: RangeLike, *, include_prereleases: bool = False) -> bool:
    """Return True when ``version`` falls inside ``range_``."""
    parsed_range = _coerce_range(range_)
    parsed_version = _coerce_version(version)
    _check_bool("include_prereleases", include_prereleases)
    return parsed_range.matches(parsed_version, include_prereleases=include_prereleases)


def resolve_range(
    range_: RangeLike,
    candidates: Iterable[VersionLike],
    *,
    include_prereleases: bool = False,
) -> tuple[SemVer, ...]:
    """Return the candidates inside ``range_``, sorted ascending and de-duplicated.

    Candidates may be strings or :class:`SemVer` objects.  Any malformed
    candidate raises :class:`SemverRangeError`, even if it would not match.
    """
    parsed_range = _coerce_range(range_)
    _check_bool("include_prereleases", include_prereleases)
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise TypeError("candidates must be an iterable of versions")
    parsed = [_coerce_version(item) for item in candidates]
    matched = {
        v for v in parsed
        if parsed_range.matches(v, include_prereleases=include_prereleases)
    }
    return tuple(sorted(matched, key=SemVer.sort_key))


def max_satisfying(
    range_: RangeLike,
    candidates: Iterable[VersionLike],
    *,
    include_prereleases: bool = False,
) -> SemVer | None:
    """Return the highest matching candidate, or None when nothing matches."""
    matches = resolve_range(range_, candidates, include_prereleases=include_prereleases)
    return matches[-1] if matches else None
