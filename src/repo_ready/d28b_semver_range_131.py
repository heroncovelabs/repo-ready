"""Parse semver ranges (``^``, ``~``, ``>=``, ``<``) and resolve release versions (d28b-131).

Pure standard library.  A range is one or more whitespace-separated
comparators that must all hold, e.g. ``">=1.2.0 <2.0.0"`` or ``"^1.4"``.

- ``^X.Y.Z``: compatible with the version, the left-most non-zero part fixed;
- ``~X.Y.Z``: patch-level changes (``~X`` allows minor changes);
- ``>=V`` / ``<V``: lower inclusive / upper exclusive bound.

Partial versions (``1`` or ``1.2``) are allowed in range operands and are
filled with zeros.  Anything else (``||``, ``>``, ``<=``, ``*``, empty input,
malformed versions) raises :class:`ValueError`.  Pre-release versions only
match when ``include_prerelease`` is true.  Results are sorted ascending and
deduplicated, so output never depends on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Comparator",
    "SemVer",
    "VersionRange",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "resolve_versions",
    "satisfies",
]

_NUM = r"(0|[1-9][0-9]*)"
_IDENT = r"[0-9A-Za-z-]+"
_FULL_RE = re.compile(
    rf"^{_NUM}\.{_NUM}\.{_NUM}(?:-({_IDENT}(?:\.{_IDENT})*))?(?:\+({_IDENT}(?:\.{_IDENT})*))?$"
)
_PARTIAL_RE = re.compile(rf"^{_NUM}(?:\.{_NUM})?$")
_OPERATORS = (">=", "<", "^", "~")


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def _key(self) -> tuple:
        if self.prerelease:
            pre: tuple = (
                0,
                tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in self.prerelease),
            )
        else:
            pre = (1, ())
        return (self.major, self.minor, self.patch, pre)

    def sort_key(self) -> tuple:
        """Total order: precedence first, then build metadata for determinism."""
        return (self._key(), self.build)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Comparator:
    operator: str  # ">=" or "<"
    version: SemVer

    def matches(self, version: SemVer) -> bool:
        if self.operator == ">=":
            return version._key() >= self.version._key()
        return version._key() < self.version._key()


@dataclass(frozen=True)
class VersionRange:
    text: str
    comparators: tuple[Comparator, ...]

    def matches(self, version: SemVer, *, include_prerelease: bool = False) -> bool:
        if version.prerelease and not include_prerelease:
            return False
        return all(c.matches(version) for c in self.comparators)


def parse_version(text: str) -> SemVer:
    """Parse a full ``MAJOR.MINOR.PATCH[-pre][+build]`` version."""
    if not isinstance(text, str):
        raise ValueError(f"version must be a string, got {type(text).__name__}")
    match = _FULL_RE.match(text)
    if match is None:
        raise ValueError(f"invalid semver version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    pre_ids = tuple(pre.split(".")) if pre else ()
    for ident in pre_ids:
        if ident.isdigit() and len(ident) > 1 and ident[0] == "0":
            raise ValueError(f"invalid semver version: {text!r}")
    return SemVer(
        int(major), int(minor), int(patch), pre_ids, tuple(build.split(".")) if build else ()
    )


def _parse_operand(text: str, token: str) -> tuple[SemVer, int]:
    """Return the zero-filled version and the number of parts given (1-3)."""
    partial = _PARTIAL_RE.match(text)
    if partial is not None:
        major, minor = partial.groups()
        return SemVer(int(major), int(minor or 0), 0), 2 if minor is not None else 1
    try:
        return parse_version(text), 3
    except ValueError:
        raise ValueError(f"invalid range comparator: {token!r}") from None


def _expand(op: str, operand: SemVer, parts: int) -> tuple[Comparator, ...]:
    lower = Comparator(">=", operand)
    if op == ">=":
        return (lower,)
    if op == "<":
        return (Comparator("<", operand),)
    major, minor, patch = operand.major, operand.minor, operand.patch
    if op == "~":
        upper = SemVer(major + 1, 0, 0) if parts == 1 else SemVer(major, minor + 1, 0)
    elif major > 0 or parts == 1:
        upper = SemVer(major + 1, 0, 0)
    elif minor > 0 or parts == 2:
        upper = SemVer(0, minor + 1, 0)
    else:
        upper = SemVer(0, 0, patch + 1)
    return (lower, Comparator("<", upper))


def parse_range(text: str) -> VersionRange:
    """Parse a range string into a :class:`VersionRange` (fail-closed)."""
    if not isinstance(text, str):
        raise ValueError(f"range must be a string, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise ValueError("range must not be empty")
    comparators: list[Comparator] = []
    for token in tokens:
        op = next((o for o in _OPERATORS if token.startswith(o)), None)
        if op is None:
            raise ValueError(f"invalid range comparator: {token!r}")
        operand_text = token[len(op):]
        if not operand_text:
            raise ValueError(f"invalid range comparator: {token!r}")
        operand, parts = _parse_operand(operand_text, token)
        comparators.extend(_expand(op, operand, parts))
    return VersionRange(" ".join(tokens), tuple(comparators))


def satisfies(version: str, range_text: str, *, include_prerelease: bool = False) -> bool:
    """Return whether ``version`` satisfies ``range_text``."""
    return parse_range(range_text).matches(
        parse_version(version), include_prerelease=include_prerelease
    )


def resolve_versions(
    versions: Iterable[str], range_text: str, *, include_prerelease: bool = False
) -> list[SemVer]:
    """Return the matching versions, ascending and deduplicated.

    Every input is validated, matching or not.  An empty input gives ``[]``.
    """
    parsed_range = parse_range(range_text)
    if isinstance(versions, str):
        raise ValueError("versions must be an iterable of strings, not a string")
    unique = {v: v for v in (parse_version(item) for item in versions)}
    return sorted(
        (v for v in unique if parsed_range.matches(v, include_prerelease=include_prerelease)),
        key=SemVer.sort_key,
    )


def max_satisfying(
    versions: Iterable[str], range_text: str, *, include_prerelease: bool = False
) -> SemVer | None:
    """Return the highest matching version, or ``None`` when nothing matches."""
    matches = resolve_versions(versions, range_text, include_prerelease=include_prerelease)
    return matches[-1] if matches else None
