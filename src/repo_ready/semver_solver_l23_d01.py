"""Deterministic PEP 440 version constraints and backtracking resolution.

:func:`parse_version` understands PEP 440 versions (epochs, pre-, post- and
dev-releases and local labels) and orders them as PEP 440 prescribes.
:class:`SpecifierSet` evaluates comma separated clauses using ``==``, ``!=``,
``>=``, ``<=``, ``>``, ``<`` and ``~=``, including ``==X.*``/``!=X.*``
prefix matching.  Pre-releases only match when requested explicitly or when a
clause itself names a pre-release.

:func:`resolve` walks a package index (``name -> version -> {dependency:
specifier}``) depth first, always trying the highest compatible version
first and backtracking when a later choice contradicts an earlier one.  Every
dead end is recorded as a :class:`Conflict`; if no assignment satisfies all
constraints a :class:`ResolutionError` lists them.  Packages are visited in
normalised-name order so identical inputs always give identical results.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "ROOT",
    "Conflict",
    "InvalidSpecifier",
    "InvalidVersion",
    "PackageIndex",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "parse_version",
    "resolve",
]

ROOT = "<root>"

PackageIndex = Mapping[str, Mapping[str, Mapping[str, str]]]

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
_SPECIFIER_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)")
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised for strings that are not PEP 440 versions."""


class InvalidSpecifier(ValueError):
    """Raised for malformed version specifiers."""


def canonicalize_name(name: str) -> str:
    """Normalise a project name per PEP 503."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@functools.total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; compare with the usual operators."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] = ()

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def is_postrelease(self) -> bool:
        return self.post is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def base(self) -> Version:
        """The epoch and release segments only."""
        return Version(self.epoch, self.release)

    def _key(self) -> tuple[object, ...]:
        release = self.release
        while len(release) > 1 and release[-1] == 0:
            release = release[:-1]
        if self.pre is not None:
            pre: tuple[object, ...] = (1, *self.pre)
        elif self.dev is not None and self.post is None:
            pre = (0,)  # X.devN sorts before X.aN
        else:
            pre = (2,)
        post = (0,) if self.post is None else (1, self.post)
        dev = (1,) if self.dev is None else (0, self.dev)
        local = tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local)
        return self.epoch, release, pre, post, dev, local

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other: Version) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        text = f"{self.epoch}!" if self.epoch else ""
        text += ".".join(str(part) for part in self.release)
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local:
            text += "+" + ".".join(str(part) for part in self.local)
        return text


def parse_version(text: str) -> Version:
    """Parse ``text`` as a PEP 440 version, normalising alternate spellings."""
    match = _VERSION_RE.fullmatch(text.strip())
    if match is None:
        raise InvalidVersion(f"invalid version: {text!r}")
    pre = None
    if match.group("pre_l"):
        label = match.group("pre_l").lower()
        pre = (_PRE_ALIASES.get(label, label), int(match.group("pre_n") or 0))
    post = None
    if match.group("post_n1") is not None:
        post = int(match.group("post_n1"))
    elif match.group("post_l"):
        post = int(match.group("post_n2") or 0)
    dev = int(match.group("dev_n") or 0) if match.group("dev_l") else None
    local: tuple[int | str, ...] = ()
    if match.group("local"):
        local = tuple(
            int(part) if part.isdigit() else part
            for part in re.split(r"[-_.]", match.group("local").lower())
        )
    return Version(
        epoch=int(match.group("epoch") or 0),
        release=tuple(int(part) for part in match.group("release").split(".")),
        pre=pre,
        post=post,
        dev=dev,
        local=local,
    )


@dataclass(frozen=True)
class Specifier:
    """A single ``<op><version>`` clause such as ``~=1.4`` or ``==2.*``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text.strip())
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        op, raw = match.group("op"), match.group("version")
        wildcard = raw.endswith(".*")
        if wildcard:
            if op not in ("==", "!="):
                raise InvalidSpecifier(f"wildcard not allowed with {op!r}: {text!r}")
            raw = raw[:-2]
        try:
            version = parse_version(raw)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {text!r}") from exc
        if wildcard and version != version.base:
            raise InvalidSpecifier(f"wildcard needs a plain release: {text!r}")
        if op == "~=" and len(version.release) < 2:
            raise InvalidSpecifier(f"~= needs at least two release segments: {text!r}")
        if version.local and op not in ("==", "!="):
            raise InvalidSpecifier(f"local versions only allowed with == and !=: {text!r}")
        return cls(op, version, wildcard)

    def contains(self, candidate: Version) -> bool:
        """Return whether ``candidate`` satisfies this clause."""
        target = self.version
        if self.operator == "==":
            return self._matches(candidate)
        if self.operator == "!=":
            return not self._matches(candidate)
        if self.operator == "~=":
            prefix = Version(target.epoch, target.release[:-1])
            return candidate.public >= target and _prefix_match(candidate, prefix)
        if self.operator == ">=":
            return candidate.public >= target
        if self.operator == "<=":
            return candidate.public <= target
        if self.operator == ">":
            # >1.0 must not admit 1.0.post1 unless the clause names a post-release.
            if candidate.is_postrelease and not target.is_postrelease and candidate.base == target.base:
                return False
            return candidate.public > target
        # <1.0 must not admit 1.0rc1 unless the clause names a pre-release.
        if candidate.is_prerelease and not target.is_prerelease and candidate.base == target.base:
            return False
        return candidate.public < target

    def _matches(self, candidate: Version) -> bool:
        if self.wildcard:
            return _prefix_match(candidate, self.version)
        if self.version.local:
            return candidate == self.version
        return candidate.public == self.version

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


def _prefix_match(candidate: Version, prefix: Version) -> bool:
    width = len(prefix.release)
    release = (candidate.release + (0,) * width)[:width]
    return candidate.epoch == prefix.epoch and release == prefix.release


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [part for part in (piece.strip() for piece in text.split(",")) if part]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    def contains(self, candidate: Version | str, *, prereleases: bool = False) -> bool:
        """Return whether ``candidate`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or one of the
        clauses names a pre-release itself.
        """
        if isinstance(candidate, str):
            candidate = parse_version(candidate)
        if candidate.is_prerelease and not prereleases:
            if not any(spec.version.is_prerelease for spec in self.specifiers):
                return False
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Conflict:
    """A package for which no available version met all its constraints.

    ``constraints`` pairs each requiring party (``ROOT`` or ``"name
    version"``) with the specifier it imposed; ``selected`` is the version
    already chosen when a later requirement contradicted it.
    """

    package: str
    constraints: tuple[tuple[str, str], ...]
    available: tuple[str, ...]
    selected: str | None = None

    def explain(self) -> str:
        wanted = ", ".join(f"{origin} requires {self.package}{spec or ' (any)'}" for origin, spec in self.constraints)
        if self.selected is not None:
            return f"{self.package} {self.selected} was selected but {wanted}"
        if not self.available:
            return f"{self.package} is not in the package index ({wanted})"
        versions = ", ".join(self.available)
        return f"no version of {self.package} satisfies all constraints: {wanted}; available: {versions}"


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied together."""

    def __init__(self, conflicts: tuple[Conflict, ...]) -> None:
        self.conflicts = conflicts
        lines = ["dependency resolution failed:"]
        lines.extend(f"  - {conflict.explain()}" for conflict in conflicts)
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class _Constraint:
    spec: SpecifierSet
    origin: str


_Constraints = dict[str, tuple[_Constraint, ...]]


@dataclass
class _Resolver:
    index: dict[str, dict[Version, dict[str, SpecifierSet]]]
    prereleases: bool
    conflicts: list[Conflict] = field(default_factory=list)

    def solve(self, pins: dict[str, Version], constraints: _Constraints) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        available = sorted(self.index.get(name, {}), reverse=True)
        candidates = [
            version
            for version in available
            if all(c.spec.contains(version, prereleases=self.prereleases) for c in constraints[name])
        ]
        if not candidates:
            self._record(name, constraints[name], available)
            return None
        for version in candidates:
            extended = dict(constraints)
            clash = None
            for dep, spec in sorted(self.index[name][version].items()):
                extended[dep] = extended.get(dep, ()) + (_Constraint(spec, f"{name} {version}"),)
                if clash is None and dep in pins and not spec.contains(pins[dep], prereleases=True):
                    clash = dep
            if clash is not None:
                self._record(clash, extended[clash], (), selected=pins[clash])
                continue
            result = self.solve({**pins, name: version}, extended)
            if result is not None:
                return result
        return None

    def _record(
        self,
        name: str,
        constraints: tuple[_Constraint, ...],
        available: list[Version] | tuple[()],
        selected: Version | None = None,
    ) -> None:
        conflict = Conflict(
            package=name,
            constraints=tuple((c.origin, str(c.spec)) for c in constraints),
            available=tuple(str(version) for version in available),
            selected=None if selected is None else str(selected),
        )
        if conflict not in self.conflicts:
            self.conflicts.append(conflict)


def resolve(
    requirements: Mapping[str, str],
    index: PackageIndex,
    *,
    prereleases: bool = False,
) -> dict[str, Version]:
    """Pick the highest compatible version of every transitively required package.

    ``requirements`` maps root package names to specifier strings (``""``
    means any version); ``index`` maps each package to its available versions
    and their dependency specifiers.  The result is ordered by normalised
    name.  Raises :class:`ResolutionError` when the constraints are
    unsatisfiable.
    """
    parsed_index = {
        canonicalize_name(name): {
            parse_version(version): {canonicalize_name(dep): SpecifierSet.parse(spec) for dep, spec in deps.items()}
            for version, deps in versions.items()
        }
        for name, versions in index.items()
    }
    root: _Constraints = {
        canonicalize_name(name): (_Constraint(SpecifierSet.parse(spec), ROOT),)
        for name, spec in requirements.items()
    }
    resolver = _Resolver(parsed_index, prereleases)
    result = resolver.solve({}, root)
    if result is None:
        raise ResolutionError(tuple(resolver.conflicts))
    return dict(sorted(result.items()))
