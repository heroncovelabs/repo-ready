"""Semantic version parsing, precedence ordering and range matching.

Versions follow the SemVer 2.0.0 grammar in strict form: ``MAJOR.MINOR.PATCH``
with optional ``-prerelease`` and ``+build`` suffixes and no leading ``v``.

Precedence follows SemVer 2.0.0 section 11. Build metadata is ignored for
precedence; it is only used as a final tie-break so that sorting is total and
deterministic.

A range is a whitespace-separated list of comparator tokens that must all hold:

* ``1.2.3`` or ``=1.2.3``  exact precedence match
* ``>=1.2.3``              greater than or equal
* ``<=1.2.3``              less than or equal
* ``^1.2.3``               ``>=1.2.3 <2.0.0``; for ``0.x`` ``^0.2.3`` is ``<0.3.0``
                           and ``^0.0.3`` is ``<0.0.4``
* ``~1.2.3``               ``>=1.2.3 <1.3.0``

Partial versions such as ``1.2`` are rejected in every token.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, Union

__all__ = [
    "SemVer",
    "SemVerError",
    "Predicate",
    "parse_version",
    "parse_range",
    "compare_versions",
    "satisfies",
    "sort_versions",
    "filter_versions",
    "max_satisfying",
]

_IDENT_PATTERN = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-(" + _IDENT_PATTERN + r"(?:\." + _IDENT_PATTERN + r")*))?"
    r"(?:\+(" + _IDENT_PATTERN + r"(?:\." + _IDENT_PATTERN + r")*))?"
)

_OPERATORS = (">=", "<=", "^", "~", "=")


class SemVerError(ValueError):
    """Raised for malformed versions, malformed ranges or invalid input types."""


@dataclass(frozen=True)
class SemVer:
    """An immutable parsed semantic version."""

    major: int
    minor: int
    patch: int
    prerelease: Tuple[str, ...] = ()
    build: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for label, value in (("major", self.major), ("minor", self.minor), ("patch", self.patch)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise SemVerError(f"{label} must be a non-negative integer, got {value!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Predicate:
    """A single comparison of a version against a bound.

    ``op`` is one of ``"="``, ``">="``, ``"<="`` or ``"<"``.
    """

    op: str
    version: SemVer

    def matches(self, candidate: SemVer) -> bool:
        cmp = compare_versions(candidate, self.version)
        if self.op == "=":
            return cmp == 0
        if self.op == ">=":
            return cmp >= 0
        if self.op == "<=":
            return cmp <= 0
        if self.op == "<":
            return cmp < 0
        raise SemVerError(f"unknown predicate operator {self.op!r}")


def _split_identifiers(raw: Optional[str], label: str, forbid_leading_zero: bool) -> Tuple[str, ...]:
    if raw is None:
        return ()
    identifiers = tuple(raw.split("."))
    for ident in identifiers:
        if not ident:
            raise SemVerError(f"empty {label} identifier in {raw!r}")
        if forbid_leading_zero and ident.isdigit() and len(ident) > 1 and ident[0] == "0":
            raise SemVerError(f"numeric {label} identifier must not have leading zeros: {ident!r}")
    return identifiers


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer string such as ``"1.2.3-rc.1+build.7"``.

    Surrounding whitespace is ignored. Raises ``SemVerError`` for non-string
    input, empty input, and any malformed version.
    """
    if not isinstance(text, str):
        raise SemVerError(f"version must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise SemVerError("version must not be empty")
    match = _VERSION_RE.fullmatch(stripped)
    if match is None:
        raise SemVerError(f"malformed semantic version: {text!r}")
    major, minor, patch = (int(match.group(i)) for i in (1, 2, 3))
    prerelease = _split_identifiers(match.group(4), "prerelease", forbid_leading_zero=True)
    build = _split_identifiers(match.group(5), "build", forbid_leading_zero=False)
    return SemVer(major, minor, patch, prerelease, build)


def _identifier_key(ident: str) -> Tuple[int, int, str]:
    if ident.isdigit():
        return (0, int(ident), "")
    return (1, 0, ident)


def _precedence_key(version: SemVer) -> Tuple[object, ...]:
    # A release (no prerelease) sorts above any prerelease with the same core.
    release_flag = 0 if version.prerelease else 1
    identifiers = tuple(_identifier_key(i) for i in version.prerelease)
    return (version.major, version.minor, version.patch, release_flag, identifiers)


def _sort_key(version: SemVer) -> Tuple[object, ...]:
    return (_precedence_key(version), version.build)


def _coerce(version: Union[str, SemVer]) -> SemVer:
    if isinstance(version, SemVer):
        return version
    return parse_version(version)


def compare_versions(left: Union[str, SemVer], right: Union[str, SemVer]) -> int:
    """Return -1, 0 or 1 comparing two versions by SemVer precedence.

    Build metadata is ignored, so ``1.0.0+a`` and ``1.0.0+b`` compare equal.
    """
    a = _precedence_key(_coerce(left))
    b = _precedence_key(_coerce(right))
    if a < b:
        return -1
    if a > b:
        return 1
    return 0


def _expand_token(token: str) -> Tuple[Predicate, ...]:
    op = "="
    body = token
    for prefix in _OPERATORS:
        if token.startswith(prefix):
            op = prefix
            body = token[len(prefix):]
            break
    base = parse_version(body)
    if op == "=":
        return (Predicate("=", base),)
    if op == ">=":
        return (Predicate(">=", base),)
    if op == "<=":
        return (Predicate("<=", base),)
    if op == "^":
        if base.major > 0:
            upper = SemVer(base.major + 1, 0, 0)
        elif base.minor > 0:
            upper = SemVer(0, base.minor + 1, 0)
        else:
            upper = SemVer(0, 0, base.patch + 1)
        return (Predicate(">=", base), Predicate("<", upper))
    # op == "~"
    upper = SemVer(base.major, base.minor + 1, 0)
    return (Predicate(">=", base), Predicate("<", upper))


def parse_range(text: str) -> Tuple[Predicate, ...]:
    """Parse a range string into the predicates that must all hold.

    Raises ``SemVerError`` for non-string input, an empty range, or any
    malformed token.
    """
    if not isinstance(text, str):
        raise SemVerError(f"range must be a string, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise SemVerError("range must not be empty")
    predicates: list[Predicate] = []
    for token in tokens:
        predicates.extend(_expand_token(token))
    return tuple(predicates)


def satisfies(version: Union[str, SemVer], range_text: str) -> bool:
    """Return True when ``version`` satisfies every comparator in ``range_text``."""
    candidate = _coerce(version)
    return all(predicate.matches(candidate) for predicate in parse_range(range_text))


def sort_versions(
    versions: Iterable[Union[str, SemVer]], *, descending: bool = False
) -> list[SemVer]:
    """Parse and sort versions by precedence, then build metadata.

    The result is deterministic for any input order. Raises ``SemVerError``
    if any entry is malformed.
    """
    parsed = [_coerce(v) for v in versions]
    return sorted(parsed, key=_sort_key, reverse=descending)


def filter_versions(
    versions: Iterable[Union[str, SemVer]], range_text: str
) -> list[SemVer]:
    """Return the versions satisfying ``range_text`` in ascending order."""
    predicates = parse_range(range_text)
    parsed = [_coerce(v) for v in versions]
    matching = [v for v in parsed if all(p.matches(v) for p in predicates)]
    return sorted(matching, key=_sort_key)


def max_satisfying(
    versions: Iterable[Union[str, SemVer]], range_text: str
) -> Optional[SemVer]:
    """Return the highest version satisfying ``range_text``, or None if none match."""
    matching = filter_versions(versions, range_text)
    return matching[-1] if matching else None
