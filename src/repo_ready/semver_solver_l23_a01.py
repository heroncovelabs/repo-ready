"""Deterministic PEP 440 version constraint solver.

This module implements, using the standard library only:

* PEP 440-style version parsing and ordering (:func:`parse_version`,
  :class:`Version`), covering epochs, release segments, pre-releases
  (``a``/``b``/``rc``), post-releases, dev-releases and local labels.
* Constraint evaluation for the ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<``,
  ``~=`` and ``===`` operators, including ``==X.*``/``!=X.*`` prefix matching
  (:class:`Specifier`, :class:`SpecifierSet`).
* A backtracking resolver (:func:`resolve`) that picks the highest compatible
  version of each package across a transitive dependency graph and raises
  :class:`ResolutionConflict` with a readable explanation when the
  constraints cannot be satisfied.

Resolution is deterministic: packages are visited in a stable order and
candidates are tried from the highest version down, so identical inputs
always produce identical pins and identical conflict messages.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import total_ordering
from typing import Any

__all__ = [
    "InvalidRequirement",
    "InvalidSpecifier",
    "InvalidVersion",
    "Requirement",
    "ResolutionConflict",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "parse_requirement",
    "parse_version",
    "resolve",
]


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a version constraint cannot be parsed."""


class InvalidRequirement(ValueError):
    """Raised when a requirement string cannot be parsed."""


class ResolutionConflict(Exception):
    """Raised when no set of pins satisfies every constraint.

    ``package`` names the package whose constraints could not be met and
    ``constraints`` lists ``(specifier, origin)`` pairs that were in force.
    """

    def __init__(
        self,
        message: str,
        package: str = "",
        constraints: tuple[tuple[str, str], ...] = (),
    ) -> None:
        super().__init__(message)
        self.package = package
        self.constraints = constraints


_NORMALIZE_RE = re.compile(r"[-_.]+")


def canonicalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project name."""
    return _NORMALIZE_RE.sub("-", name.strip()).lower()


_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_l>a|b|c|rc|alpha|beta|pre|preview)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?:(?:-(?P<post_n1>[0-9]+))|(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?))?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PRE_ALIASES = {
    "a": "a",
    "alpha": "a",
    "b": "b",
    "beta": "b",
    "c": "rc",
    "rc": "rc",
    "pre": "rc",
    "preview": "rc",
}

# Sentinels for the ordering key: _NEG sorts before everything, _POS after.
_NEG = (-1,)
_POS = (1,)


@total_ordering
@dataclass(frozen=True)
class Version:
    """A parsed PEP 440 version."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] | None = None
    _key: tuple[Any, ...] = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_key", self._compute_key())

    def _compute_key(self) -> tuple[Any, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple[Any, ...] = _NEG  # 1.0.dev0 < 1.0a0
        elif self.pre is None:
            pre_key = _POS
        else:
            pre_key = (0, ("a", "b", "rc").index(self.pre[0]), self.pre[1])
        post_key: tuple[Any, ...] = _NEG if self.post is None else (0, self.post)
        dev_key: tuple[Any, ...] = _POS if self.dev is None else (0, self.dev)
        if self.local is None:
            local_key: tuple[Any, ...] = ()
        else:
            # Numeric segments sort after alphanumeric ones (PEP 440).
            local_key = tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local)
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, (1,) + local_key if self.local else (0,))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __lt__(self, other: Version) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key < other._key

    def __hash__(self) -> int:
        return hash(self._key)

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def is_postrelease(self) -> bool:
        return self.post is not None

    @property
    def is_devrelease(self) -> bool:
        return self.dev is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev, None)

    @property
    def base_version(self) -> Version:
        """Epoch and release segment only."""
        return Version(self.epoch, self.release)

    def __str__(self) -> str:
        text = ""
        if self.epoch:
            text += f"{self.epoch}!"
        text += ".".join(str(part) for part in self.release)
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local is not None:
            text += "+" + ".".join(str(part) for part in self.local)
        return text


def parse_version(text: str | Version) -> Version:
    """Parse ``text`` into a :class:`Version`, raising :class:`InvalidVersion`."""
    if isinstance(text, Version):
        return text
    if not isinstance(text, str):
        raise InvalidVersion(f"version must be a string, not {type(text).__name__}")
    match = _VERSION_RE.match(text)
    if match is None:
        raise InvalidVersion(f"invalid version: {text!r}")
    epoch = int(match.group("epoch") or 0)
    release = tuple(int(part) for part in match.group("release").split("."))
    pre = None
    if match.group("pre_l"):
        pre = (_PRE_ALIASES[match.group("pre_l").lower()], int(match.group("pre_n") or 0))
    post = None
    if match.group("post_n1") is not None:
        post = int(match.group("post_n1"))
    elif match.group("post_l"):
        post = int(match.group("post_n2") or 0)
    dev = None
    if match.group("dev_l"):
        dev = int(match.group("dev_n") or 0)
    local = None
    if match.group("local"):
        local = tuple(
            int(part) if part.isdigit() else part.lower() for part in re.split(r"[-_.]", match.group("local"))
        )
    return Version(epoch, release, pre, post, dev, local)


_SPEC_RE = re.compile(r"^\s*(?P<op>===|~=|==|!=|>=|<=|>|<)\s*(?P<version>[^\s,;]+)\s*$")


def _pad(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * max(0, length - len(release))


@dataclass(frozen=True)
class Specifier:
    """A single version constraint such as ``>=1.2`` or ``~=2.1.0``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPEC_RE.match(text)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        op, version = match.group("op"), match.group("version")
        if op == "===":
            return cls(op, version)
        wildcard = version.endswith(".*")
        if wildcard and op not in ("==", "!="):
            raise InvalidSpecifier(f"wildcard is only allowed with == or !=: {text!r}")
        try:
            parsed = parse_version(version[:-2] if wildcard else version)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {text!r}") from exc
        if op == "~=" and len(parsed.release) < 2:
            raise InvalidSpecifier(f"~= requires at least two release segments: {text!r}")
        if parsed.local is not None and op not in ("==", "!="):
            raise InvalidSpecifier(f"local versions are only allowed with == or !=: {text!r}")
        return cls(op, version)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"

    @property
    def mentions_prerelease(self) -> bool:
        if self.operator == "===":
            return False
        text = self.version[:-2] if self.version.endswith(".*") else self.version
        return parse_version(text).is_prerelease

    def contains(self, version: str | Version, prereleases: bool | None = None) -> bool:
        """Return whether ``version`` satisfies this constraint.

        Pre-releases are rejected unless ``prereleases`` is true or, when it
        is ``None``, the specifier itself names a pre-release.
        """
        if self.operator == "===":
            return str(version).strip().lower() == self.version.lower()
        candidate = parse_version(version)
        allow_pre = self.mentions_prerelease if prereleases is None else prereleases
        if candidate.is_prerelease and not allow_pre:
            return False
        op = self.operator
        if self.version.endswith(".*"):
            prefix = parse_version(self.version[:-2])
            matched = _prefix_match(candidate, prefix)
            return matched if op == "==" else not matched
        spec = parse_version(self.version)
        if op == "==":
            target = candidate if spec.local is not None else candidate.public
            return target == spec
        if op == "!=":
            target = candidate if spec.local is not None else candidate.public
            return target != spec
        public = candidate.public
        if op == "~=":
            prefix = Version(spec.epoch, spec.release[:-1])
            return public >= spec and _prefix_match(public, prefix)
        if op == ">=":
            return public >= spec
        if op == "<=":
            return public <= spec
        if op == ">":
            if public <= spec:
                return False
            # >V excludes post-releases of V unless V is itself a post-release.
            if not spec.is_postrelease and public.is_postrelease and public.base_version == spec.base_version:
                return False
            return True
        if op == "<":
            if public >= spec:
                return False
            # <V excludes pre-releases of V unless V is itself a pre-release.
            if not spec.is_prerelease and public.is_prerelease and public.base_version == spec.base_version:
                return False
            return True
        raise InvalidSpecifier(f"unknown operator: {op!r}")  # pragma: no cover


def _prefix_match(candidate: Version, prefix: Version) -> bool:
    if candidate.epoch != prefix.epoch:
        return False
    length = len(prefix.release)
    if _pad(candidate.release, length)[:length] != prefix.release:
        return False
    if prefix.pre is not None and candidate.pre != prefix.pre:
        return False
    if prefix.post is not None and candidate.post != prefix.post:
        return False
    if prefix.dev is not None and candidate.dev != prefix.dev:
        return False
    return True


@dataclass(frozen=True)
class SpecifierSet:
    """A comma-separated conjunction of :class:`Specifier` constraints."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        text = text.strip()
        if not text:
            return cls(())
        parts = [part for part in text.split(",")]
        if any(not part.strip() for part in parts):
            raise InvalidSpecifier(f"empty constraint in {text!r}")
        return cls(tuple(Specifier.parse(part) for part in parts))

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)

    def __bool__(self) -> bool:
        return bool(self.specifiers)

    def __and__(self, other: SpecifierSet) -> SpecifierSet:
        return SpecifierSet(self.specifiers + other.specifiers)

    def contains(self, version: str | Version, prereleases: bool | None = None) -> bool:
        if prereleases is None:
            prereleases = any(spec.mentions_prerelease for spec in self.specifiers)
        candidate = parse_version(version)
        if candidate.is_prerelease and not prereleases:
            return False
        return all(spec.contains(candidate, prereleases=True) for spec in self.specifiers)

    def __contains__(self, version: str | Version) -> bool:
        return self.contains(version)

    def filter(self, versions: Iterable[str | Version], prereleases: bool | None = None) -> list[Version]:
        """Return matching versions, highest first."""
        parsed = sorted({parse_version(v) for v in versions}, reverse=True)
        return [v for v in parsed if self.contains(v, prereleases=prereleases)]


_REQ_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*"
    r"(?:\[(?P<extras>[^\]]*)\])?\s*"
    r"(?:\(?(?P<spec>[^;()]*)\)?)?\s*"
    r"(?:;\s*(?P<marker>.*))?$"
)


@dataclass(frozen=True)
class Requirement:
    """A parsed requirement such as ``requests[socks]>=2.0,<3; python_version>'3'``."""

    name: str
    specifier: SpecifierSet = SpecifierSet()
    extras: tuple[str, ...] = ()
    marker: str = ""

    @property
    def key(self) -> str:
        return canonicalize_name(self.name)

    def __str__(self) -> str:
        text = self.name
        if self.extras:
            text += "[" + ",".join(self.extras) + "]"
        text += str(self.specifier)
        if self.marker:
            text += f"; {self.marker}"
        return text


def parse_requirement(text: str | Requirement) -> Requirement:
    """Parse a PEP 508-style requirement (URL requirements are not supported)."""
    if isinstance(text, Requirement):
        return text
    match = _REQ_RE.match(text)
    if match is None:
        raise InvalidRequirement(f"invalid requirement: {text!r}")
    extras = tuple(
        sorted(canonicalize_name(e) for e in (match.group("extras") or "").split(",") if e.strip())
    )
    try:
        spec = SpecifierSet.parse(match.group("spec") or "")
    except InvalidSpecifier as exc:
        raise InvalidRequirement(f"invalid requirement: {text!r}: {exc}") from exc
    return Requirement(match.group("name"), spec, extras, (match.group("marker") or "").strip())


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

Index = Mapping[str, Mapping[str, Iterable[str]]]

_ROOT = "<root>"


@dataclass(frozen=True)
class _State:
    pins: Mapping[str, Version]
    constraints: Mapping[str, tuple[tuple[SpecifierSet, str], ...]]


def _normalize_index(index: Index) -> dict[str, dict[Version, tuple[Requirement, ...]]]:
    normalized: dict[str, dict[Version, tuple[Requirement, ...]]] = {}
    for name, releases in index.items():
        key = canonicalize_name(name)
        bucket = normalized.setdefault(key, {})
        for version_text, deps in releases.items():
            if isinstance(deps, str):
                raise TypeError(f"dependencies of {name} {version_text} must be a list, not a string")
            bucket[parse_version(version_text)] = tuple(parse_requirement(dep) for dep in deps)
    return normalized


def _describe(constraints: Iterable[tuple[SpecifierSet, str]]) -> str:
    parts = []
    for spec, origin in constraints:
        parts.append(f"{spec or '(any)'} (required by {origin})")
    return ", ".join(parts)


def resolve(
    requirements: Iterable[str | Requirement],
    index: Index,
    *,
    prereleases: bool = False,
    max_rounds: int = 100_000,
) -> dict[str, Version]:
    """Resolve ``requirements`` against ``index`` with backtracking.

    ``index`` maps project names to ``{version: [requirement, ...]}``.  The
    result maps canonical project names to the highest compatible versions
    found by depth-first search (earlier packages, in name order, are
    maximized first).  Raises :class:`ResolutionConflict` when no
    assignment satisfies every constraint, explaining which constraints
    collided, or when ``max_rounds`` candidate evaluations are exceeded.
    """
    packages = _normalize_index(index)
    root_constraints: dict[str, tuple[tuple[SpecifierSet, str], ...]] = {}
    for item in requirements:
        req = parse_requirement(item)
        root_constraints[req.key] = root_constraints.get(req.key, ()) + ((req.specifier, _ROOT),)

    failures: list[ResolutionConflict] = []
    rounds = 0

    def candidates_for(name: str, constraints: tuple[tuple[SpecifierSet, str], ...]) -> list[Version]:
        available = sorted(packages.get(name, {}), reverse=True)
        allow_pre = prereleases or any(
            spec.mentions_prerelease for combined, _ in constraints for spec in combined.specifiers
        )
        return [v for v in available if all(c.contains(v, prereleases=allow_pre) for c, _ in constraints)]

    def conflict(name: str, constraints: tuple[tuple[SpecifierSet, str], ...]) -> ResolutionConflict:
        available = sorted(packages.get(name, {}))
        if not available:
            message = f"No versions of {name!r} are available; needed by {_describe(constraints)}"
        else:
            listing = ", ".join(str(v) for v in available)
            message = (
                f"No version of {name!r} satisfies all constraints: {_describe(constraints)}; "
                f"available versions: {listing}"
            )
        return ResolutionConflict(
            message, name, tuple((str(spec) or "(any)", origin) for spec, origin in constraints)
        )

    def search(state: _State) -> dict[str, Version] | None:
        nonlocal rounds
        pending = sorted(name for name in state.constraints if name not in state.pins)
        if not pending:
            return dict(state.pins)
        # Most-constrained first (fewest candidates), ties broken by name.
        options = [(name, candidates_for(name, state.constraints[name])) for name in pending]
        name, candidates = min(options, key=lambda item: (len(item[1]), item[0]))
        if not candidates:
            failures.append(conflict(name, state.constraints[name]))
            return None
        for version in candidates:
            rounds += 1
            if rounds > max_rounds:
                raise ResolutionConflict(f"resolution exceeded {max_rounds} rounds", name)
            origin = f"{name}=={version}"
            new_constraints = dict(state.constraints)
            ok = True
            for dep in packages[name][version]:
                added = new_constraints.get(dep.key, ()) + ((dep.specifier, origin),)
                new_constraints[dep.key] = added
                pinned = state.pins.get(dep.key)
                if pinned is not None and not all(c.contains(pinned, prereleases=True) for c, _ in added):
                    failures.append(conflict(dep.key, added))
                    ok = False
                    break
            if not ok:
                continue
            pins = dict(state.pins)
            pins[name] = version
            result = search(_State(pins, new_constraints))
            if result is not None:
                return result
        return None

    result = search(_State({}, root_constraints))
    if result is None:
        if failures:
            # The first recorded failure is the one reached by the most
            # preferred (highest-version) path, which is the clearest to show.
            first = failures[0]
            total = len({f.package for f in failures})
            suffix = "" if total <= 1 else f" (backtracking also failed on {total - 1} other package(s))"
            raise ResolutionConflict(str(first) + suffix, first.package, first.constraints)
        raise ResolutionConflict("resolution failed")  # pragma: no cover
    return dict(sorted(result.items()))
