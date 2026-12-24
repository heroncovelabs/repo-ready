"""Deterministic PEP 440 version parsing and backtracking dependency resolution.

Versions follow the PEP 440 scheme (epoch, release, pre-, post- and
dev-releases, local labels) and compare in PEP 440 order.  Specifiers support
``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=`` (plus ``==X.*`` /
``!=X.*`` prefix matching), comma separated.  Pre-releases only match a
specifier set when one of its clauses names a pre-release explicitly.

:func:`resolve` walks a package index -- ``{name: {version: [requirement,
...]}}`` -- and pins every transitively required package to the highest
version compatible with all constraints, backtracking over earlier choices
when a later package cannot be satisfied.  Packages are visited in sorted
name order, so the result is fully deterministic.  When no assignment
exists, :class:`ResolutionError` explains which requirements clash.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "Conflict",
    "InvalidRequirement",
    "InvalidVersion",
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_SPECIFIER_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)")
_REQUIREMENT_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*(?P<specs>.*)"
)
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
ROOT = "<root>"


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidRequirement(ValueError):
    """Raised when a specifier or requirement string cannot be parsed."""


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEPARATOR_RE.sub("-", name).lower()


@functools.total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version ordered by PEP 440 precedence."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[str, ...] | None = None

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.fullmatch(text.strip())
        if match is None:
            raise InvalidVersion(f"invalid PEP 440 version: {text!r}")
        pre = None
        if match["pre_l"]:
            label = match["pre_l"].lower()
            pre = (_PRE_ALIASES.get(label, label), int(match["pre_n"] or 0))
        post = None
        if match["post_n1"]:
            post = int(match["post_n1"])
        elif match["post_l"]:
            post = int(match["post_n2"] or 0)
        local = None
        if match["local"]:
            local = tuple(re.split(r"[-_.]", match["local"].lower()))
        return cls(
            epoch=int(match["epoch"] or 0),
            release=tuple(int(part) for part in match["release"].split(".")),
            pre=pre,
            post=post,
            dev=int(match["dev_n"] or 0) if match["dev_l"] else None,
            local=local,
        )

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def _key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # A bare dev-release (1.0.dev1) sorts before every pre-release of 1.0.
        if self.pre is None:
            pre_key: tuple[object, ...] = (0,) if self.post is None and self.dev is not None else (2,)
        else:
            pre_key = (1, *self.pre)
        post_key = (0,) if self.post is None else (1, self.post)
        dev_key = (1,) if self.dev is None else (0, self.dev)
        local_key = tuple(
            (1, int(part), "") if part.isdigit() else (0, 0, part) for part in self.local or ()
        )
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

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

    def __str__(self) -> str:
        text = f"{self.epoch}!" if self.epoch else ""
        text += ".".join(str(part) for part in self.release)
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local is not None:
            text += "+" + ".".join(self.local)
        return text


def _release_prefix_matches(version: Version, prefix: Version) -> bool:
    size = len(prefix.release)
    padded = (version.release + (0,) * size)[:size]
    return version.epoch == prefix.epoch and padded == prefix.release


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``~=2.0.1``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text.strip())
        if match is None:
            raise InvalidRequirement(f"invalid specifier: {text!r}")
        operator, raw = match["op"], match["version"]
        wildcard = raw.endswith(".*")
        if wildcard:
            if operator not in ("==", "!="):
                raise InvalidRequirement(f"wildcard only allowed with == or !=: {text!r}")
            raw = raw[:-2]
        try:
            version = Version.parse(raw)
        except InvalidVersion as exc:
            raise InvalidRequirement(f"invalid specifier: {text!r}") from exc
        if operator == "~=" and len(version.release) < 2:
            raise InvalidRequirement(f"~= needs at least two release segments: {text!r}")
        return cls(operator, version, wildcard)

    def contains(self, version: Version) -> bool:
        target = self.version
        if self.wildcard:
            matched = _release_prefix_matches(version, target)
            return matched if self.operator == "==" else not matched
        if self.operator in ("==", "!="):
            candidate = version if target.local is not None else version.public
            return (candidate == target) == (self.operator == "==")
        if self.operator == "~=":
            prefix = Version(target.epoch, target.release[:-1])
            return version >= target and _release_prefix_matches(version, prefix)
        if self.operator == ">=":
            return version >= target
        if self.operator == "<=":
            return version <= target
        if self.operator == ">":
            return version > target
        return version < target

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of :class:`Specifier` clauses; empty matches any final release."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [part for part in text.split(",") if part.strip()]
        return cls(tuple(Specifier.parse(part) for part in clauses))

    def contains(self, version: Version, prereleases: bool | None = None) -> bool:
        if version.is_prerelease:
            allowed = prereleases
            if allowed is None:
                allowed = any(spec.version.is_prerelease for spec in self.specifiers)
            if not allowed:
                return False
        return all(spec.contains(version) for spec in self.specifiers)

    def __and__(self, other: SpecifierSet) -> SpecifierSet:
        return SpecifierSet(self.specifiers + other.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Requirement:
    """A normalised project name with its version constraints."""

    name: str
    specifier: SpecifierSet

    @classmethod
    def parse(cls, text: str) -> Requirement:
        body = text.split(";", 1)[0].strip()
        match = _REQUIREMENT_RE.fullmatch(body)
        if match is None:
            raise InvalidRequirement(f"invalid requirement: {text!r}")
        return cls(normalize_name(match["name"]), SpecifierSet.parse(match["specs"]))

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


@dataclass(frozen=True)
class Conflict:
    """Requirements on ``package`` that no available version satisfies together."""

    package: str
    requirements: tuple[tuple[Requirement, str], ...]
    available: tuple[Version, ...]

    def explain(self) -> str:
        if not self.available:
            origins = ", ".join(sorted({origin for _, origin in self.requirements}))
            return f"no versions of {self.package!r} are available (required by {origins})"
        clauses = "; ".join(
            f"{requirement} (required by {origin})" for requirement, origin in self.requirements
        )
        versions = ", ".join(str(version) for version in self.available)
        return (
            f"no version of {self.package!r} satisfies all of: {clauses}; "
            f"available versions: {versions}"
        )


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied simultaneously."""

    def __init__(self, conflict: Conflict) -> None:
        super().__init__(f"cannot resolve dependencies: {conflict.explain()}")
        self.conflict = conflict


_Index = dict[str, dict[Version, tuple[Requirement, ...]]]
_Constraints = dict[str, tuple[tuple[Requirement, str], ...]]


def _build_index(index: Mapping[str, Mapping[str, Iterable[str]]]) -> _Index:
    built: _Index = {}
    for name, releases in index.items():
        versions = built.setdefault(normalize_name(name), {})
        for raw_version, requirements in releases.items():
            versions[Version.parse(raw_version)] = tuple(
                sorted((Requirement.parse(req) for req in requirements), key=lambda r: r.name)
            )
    return built


class _Resolver:
    def __init__(self, index: _Index) -> None:
        self.index = index
        self.first_conflict: Conflict | None = None

    def _fail(self, package: str, constraints: _Constraints) -> None:
        if self.first_conflict is None:
            available = tuple(sorted(self.index.get(package, {})))
            self.first_conflict = Conflict(package, constraints[package], available)

    def solve(
        self, pinned: dict[str, Version], constraints: _Constraints
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pinned)
        if not pending:
            return pinned
        name = pending[0]
        combined = SpecifierSet()
        for requirement, _ in constraints[name]:
            combined &= requirement.specifier
        releases = self.index.get(name, {})
        candidates = sorted((v for v in releases if combined.contains(v)), reverse=True)
        if not candidates:
            self._fail(name, constraints)
            return None
        for version in candidates:
            origin = f"{name}=={version}"
            extended = dict(constraints)
            clash = None
            for dependency in releases[version]:
                extended[dependency.name] = extended.get(dependency.name, ()) + ((dependency, origin),)
                locked = pinned.get(dependency.name)
                if locked is not None and not dependency.specifier.contains(locked, prereleases=True):
                    clash = dependency.name
                    break
            if clash is not None:
                self._fail(clash, extended)
                continue
            result = self.solve({**pinned, name: version}, extended)
            if result is not None:
                return result
        return None


def resolve(
    requirements: Iterable[str], index: Mapping[str, Mapping[str, Iterable[str]]]
) -> dict[str, Version]:
    """Pin every package reachable from ``requirements`` to its highest compatible version.

    ``index`` maps each project name to its available versions, and each
    version to the requirement strings it depends on.  The returned mapping
    is keyed by normalised name in sorted order.  Raises
    :class:`ResolutionError` describing the first conflict met on the
    preferred (highest-version) search path when no solution exists.
    """
    constraints: _Constraints = {}
    for text in requirements:
        requirement = Requirement.parse(text)
        constraints[requirement.name] = constraints.get(requirement.name, ()) + ((requirement, ROOT),)
    resolver = _Resolver(_build_index(index))
    result = resolver.solve({}, constraints)
    if result is None:
        assert resolver.first_conflict is not None
        raise ResolutionError(resolver.first_conflict)
    return dict(sorted(result.items()))
