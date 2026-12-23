"""Parse SemVer 2.0 versions and sort them by precedence.

``parse_version`` accepts strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``
strings (no ``v`` prefix, no surrounding whitespace) and raises
:class:`SemVerError` with a specific message for anything else.

Precedence follows SemVer 2.0 section 11: numeric core fields compare
numerically, a pre-release version ranks below its release, numeric
pre-release identifiers compare numerically and rank below alphanumeric
ones, alphanumeric identifiers compare in ASCII order, and a shorter
identifier list ranks below a longer one sharing the same prefix.  Build
metadata is ignored for precedence; ``sort_versions`` breaks such ties on the
canonical version text so its output is fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

_IDENTIFIER_CHARS = frozenset(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-"
)
_DIGITS = frozenset("0123456789")

_IdentifierKey = tuple[int, int, str]
PrecedenceKey = tuple[int, int, int, int, tuple[_IdentifierKey, ...]]


class SemVerError(ValueError):
    """Raised when a string is not a valid SemVer 2.0 version."""


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def precedence_key(self) -> PrecedenceKey:
        """Return a key whose ordering matches SemVer 2.0 precedence."""
        return (
            self.major,
            self.minor,
            self.patch,
            0 if self.prerelease else 1,
            tuple(_identifier_key(part) for part in self.prerelease),
        )


def _identifier_key(identifier: str) -> _IdentifierKey:
    if _is_numeric(identifier):
        return (0, int(identifier), "")
    return (1, 0, identifier)


def _is_numeric(identifier: str) -> bool:
    return bool(identifier) and set(identifier) <= _DIGITS


def _parse_numeric_field(name: str, value: str, text: str) -> int:
    if not _is_numeric(value):
        raise SemVerError(
            f"invalid {name} version {value!r} in {text!r}: expected digits"
        )
    if len(value) > 1 and value.startswith("0"):
        raise SemVerError(
            f"invalid {name} version {value!r} in {text!r}: leading zero"
        )
    return int(value)


def _parse_identifiers(
    kind: str, value: str, text: str, *, allow_leading_zero: bool
) -> tuple[str, ...]:
    parts = tuple(value.split("."))
    for part in parts:
        if not part:
            raise SemVerError(f"empty {kind} identifier in {text!r}")
        if not set(part) <= _IDENTIFIER_CHARS:
            raise SemVerError(
                f"invalid character in {kind} identifier {part!r} in {text!r}"
            )
        if (
            not allow_leading_zero
            and _is_numeric(part)
            and len(part) > 1
            and part.startswith("0")
        ):
            raise SemVerError(
                f"numeric {kind} identifier {part!r} in {text!r} has a leading zero"
            )
    return parts


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer 2.0 version string."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    if not text:
        raise SemVerError("version string is empty")

    core_and_pre, plus, build_text = text.partition("+")
    if plus and not build_text:
        raise SemVerError(f"empty build metadata in {text!r}")
    core, dash, pre_text = core_and_pre.partition("-")
    if dash and not pre_text:
        raise SemVerError(f"empty pre-release in {text!r}")

    fields = core.split(".")
    if len(fields) != 3:
        raise SemVerError(
            f"version core {core!r} in {text!r} must be MAJOR.MINOR.PATCH"
        )
    major = _parse_numeric_field("major", fields[0], text)
    minor = _parse_numeric_field("minor", fields[1], text)
    patch = _parse_numeric_field("patch", fields[2], text)

    prerelease = (
        _parse_identifiers("pre-release", pre_text, text, allow_leading_zero=False)
        if dash
        else ()
    )
    build = (
        _parse_identifiers("build", build_text, text, allow_leading_zero=True)
        if plus
        else ()
    )
    return SemVer(major, minor, patch, prerelease, build)


def compare_versions(left: str | SemVer, right: str | SemVer) -> int:
    """Return -1, 0 or 1 comparing precedence; build metadata is ignored."""
    left_key = _coerce(left).precedence_key()
    right_key = _coerce(right).precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def sort_versions(
    versions: Iterable[str | SemVer], *, reverse: bool = False
) -> list[SemVer]:
    """Parse and sort versions by precedence, ties broken by canonical text.

    Every input is validated before sorting, so one invalid entry raises
    :class:`SemVerError` without returning a partial result.
    """
    if isinstance(versions, str):
        raise TypeError("versions must be an iterable of versions, not a str")
    parsed = [_coerce(version) for version in versions]
    return sorted(
        parsed,
        key=lambda version: (version.precedence_key(), str(version)),
        reverse=reverse,
    )


def sort_version_strings(
    versions: Iterable[str], *, reverse: bool = False
) -> list[str]:
    """Sort version strings by precedence, returning canonical strings."""
    return [str(version) for version in sort_versions(versions, reverse=reverse)]


def _coerce(version: str | SemVer) -> SemVer:
    if isinstance(version, SemVer):
        return version
    return parse_version(version)
