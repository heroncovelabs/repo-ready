"""PEP 440 version constraints and a deterministic backtracking resolver.

Versions
--------
:meth:`Version.parse` accepts PEP 440 versions (epoch, release, pre-, post-
and dev-release segments and a local label) including the usual spelling
variants (``1.0-alpha1``, ``1.0rev2``, ``v1.0``), and normalises them, so
``str(Version.parse("1.0-ALPHA1"))`` is ``"1.0a1"``.  Versions order as PEP 440
specifies: trailing release zeros are insignificant, dev releases sort before
pre-releases, which sort before the release, which sorts before its
post-releases.

Specifiers
----------
:class:`Specifier` evaluates one clause (``==``, ``!=``, ``>=``, ``<=``, ``>``,
``<`` or ``~=``) and :class:`SpecifierSet` a comma-separated conjunction of
them.  ``==`` and ``!=`` accept a trailing ``.*`` for prefix matching and
``~=X.Y`` means ``>=X.Y, ==X.*``.  Following PEP 440, ``>V`` never matches a
post-release of ``V`` and ``<V`` never matches a pre-release of ``V`` (unless
``V`` itself is one), and a local label on a candidate is ignored unless the
specifier names one.

Resolution
----------
:class:`Resolver` works on an injected index mapping each package name to its
available versions and, for each version, the dependencies it declares::

    {"app": {"1.0": {"lib": ">=2,<3"}}, "lib": {"2.0": {}, "2.1": {}}}

:meth:`Resolver.resolve` pins one version per package reachable from the
root requirements.  Packages are pinned in name order and each package tries
its compatible versions from highest to lowest; a choice whose consequences
cannot be satisfied is undone and the next lower version is tried.  The
result therefore depends only on the inputs.  Pre-releases are only
considered when ``allow_prereleases`` is set or a constraint on the package
names a pre-release.  When no assignment exists a :class:`ResolutionError`
is raised whose :class:`Conflict` lists every constraint on the package that
could not be satisfied, who imposed it, and the versions that were available.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import total_ordering
from typing import Mapping

ROOT = "<root>"

_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
_SPECIFIER_RE = re.compile(r"^\s*(~=|==|!=|<=|>=|<|>)\s*(\S+?)\s*$")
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


class VersionError(ValueError):
    """Raised for text that is not a valid version or specifier."""


def canonical_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: str | None = None

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.match(text)
        if match is None:
            raise VersionError(f"invalid version: {text!r}")
        pre = None
        if match["pre_l"]:
            pre = (_PRE_ALIASES[match["pre_l"].lower()], int(match["pre_n"] or 0))
        post = None
        if match["post_n1"] is not None:
            post = int(match["post_n1"])
        elif match["post_l"]:
            post = int(match["post_n2"] or 0)
        dev = int(match["dev_n"] or 0) if match["dev_l"] else None
        local = match["local"]
        return cls(
            epoch=int(match["epoch"] or 0),
            release=tuple(int(part) for part in match["release"].split(".")),
            pre=pre,
            post=post,
            dev=dev,
            local=re.sub(r"[-_]", ".", local.lower()) if local else None,
        )

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def is_postrelease(self) -> bool:
        return self.post is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return replace(self, local=None)

    def _key(self) -> tuple:
        release = _strip_zeros(self.release)
        if self.pre is None and self.post is None and self.dev is not None:
            pre: tuple = (-1,)
        elif self.pre is None:
            pre = (1,)
        else:
            pre = (0, *self.pre)
        post = (-1,) if self.post is None else (0, self.post)
        dev = (1,) if self.dev is None else (0, self.dev)
        local: tuple = ()
        if self.local is not None:
            local = tuple(
                (1, int(part), "") if part.isdigit() else (0, 0, part)
                for part in self.local.split(".")
            )
        return (self.epoch, release, pre, post, dev, local)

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
        if self.local is not None:
            text += f"+{self.local}"
        return text


def _strip_zeros(release: tuple[int, ...]) -> tuple[int, ...]:
    while len(release) > 1 and release[-1] == 0:
        release = release[:-1]
    return release


def _prefix_match(candidate: Version, epoch: int, prefix: tuple[int, ...]) -> bool:
    padded = candidate.release + (0,) * max(0, len(prefix) - len(candidate.release))
    return candidate.epoch == epoch and padded[: len(prefix)] == prefix


def _same_base(left: Version, right: Version) -> bool:
    return left.epoch == right.epoch and _strip_zeros(left.release) == _strip_zeros(
        right.release
    )


@dataclass(frozen=True)
class Specifier:
    """One version clause such as ``>=1.2`` or ``==2.*``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.match(text)
        if match is None:
            raise VersionError(f"invalid specifier: {text!r}")
        operator, raw = match.groups()
        wildcard = raw.endswith(".*")
        if wildcard and operator not in ("==", "!="):
            raise VersionError(f"wildcard is only allowed with == and !=: {text!r}")
        version = Version.parse(raw[:-2] if wildcard else raw)
        if operator == "~=" and (len(version.release) < 2 or version.local):
            raise VersionError(
                f"~= needs at least two release segments and no local label: {text!r}"
            )
        return cls(operator, version, wildcard)

    def allows(self, candidate: Version) -> bool:
        target = self.version
        public = candidate.public
        if self.operator in ("==", "!="):
            if self.wildcard:
                matched = _prefix_match(candidate, target.epoch, target.release)
            elif target.local is not None:
                matched = candidate == target
            else:
                matched = public == target
            return matched if self.operator == "==" else not matched
        if self.operator == "~=":
            return public >= target and _prefix_match(
                candidate, target.epoch, target.release[:-1]
            )
        if self.operator == ">=":
            return public >= target
        if self.operator == "<=":
            return public <= target
        if self.operator == ">":
            excluded_post = (
                candidate.is_postrelease
                and not target.is_postrelease
                and _same_base(candidate, target)
            )
            return public > target and not excluded_post
        excluded_pre = (
            candidate.is_prerelease
            and not target.is_prerelease
            and _same_base(candidate, target)
        )
        return public < target and not excluded_pre

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of specifiers; the empty set allows every version."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [clause for clause in text.split(",") if clause.strip()]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    def allows(self, candidate: Version) -> bool:
        return all(spec.allows(candidate) for spec in self.specifiers)

    @property
    def mentions_prerelease(self) -> bool:
        return any(spec.version.is_prerelease for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Constraint:
    """A specifier set on ``package`` imposed by ``origin``."""

    package: str
    specifiers: SpecifierSet
    origin: str

    def __str__(self) -> str:
        return f"{self.package}{self.specifiers} (required by {self.origin})"


@dataclass(frozen=True)
class Conflict:
    """Why ``package`` could not be pinned."""

    package: str
    constraints: tuple[Constraint, ...]
    available: tuple[Version, ...]
    pinned: Version | None = None

    def explain(self) -> str:
        if self.pinned is not None:
            headline = (
                f"{self.package} is already pinned to {self.pinned}, "
                "which does not satisfy every constraint:"
            )
        elif not self.available:
            headline = f"{self.package} has no versions in the index:"
        else:
            headline = f"no version of {self.package} satisfies every constraint:"
        lines = [headline, *(f"  - {constraint}" for constraint in self.constraints)]
        available = ", ".join(str(version) for version in self.available) or "none"
        lines.append(f"  available versions: {available}")
        return "\n".join(lines)


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied together."""

    def __init__(self, conflict: Conflict) -> None:
        super().__init__(conflict.explain())
        self.conflict = conflict


Index = Mapping[str, Mapping[str, Mapping[str, str]]]
_Constraints = dict[str, tuple[Constraint, ...]]


class Resolver:
    """Backtracking resolver over an injected package index."""

    def __init__(self, index: Index, *, allow_prereleases: bool = False) -> None:
        self._index = {
            canonical_name(name): {
                Version.parse(version): {
                    canonical_name(dep): SpecifierSet.parse(spec)
                    for dep, spec in deps.items()
                }
                for version, deps in versions.items()
            }
            for name, versions in index.items()
        }
        self._allow_prereleases = allow_prereleases

    def resolve(self, requirements: Mapping[str, str]) -> dict[str, Version]:
        """Return ``package -> pinned version`` sorted by package name.

        Raises :class:`ResolutionError` describing the first conflict met on
        the highest-version path when no assignment satisfies everything.
        """
        constraints: _Constraints = {}
        for name, spec in sorted(requirements.items()):
            constraint = Constraint(canonical_name(name), SpecifierSet.parse(spec), ROOT)
            constraints[constraint.package] = (
                *constraints.get(constraint.package, ()),
                constraint,
            )
        conflicts: list[Conflict] = []
        pins = self._search({}, constraints, conflicts)
        if pins is None:
            raise ResolutionError(conflicts[0])
        return dict(sorted(pins.items()))

    def _available(self, name: str) -> tuple[Version, ...]:
        return tuple(sorted(self._index.get(name, ()), reverse=True))

    def _candidates(self, name: str, constraints: tuple[Constraint, ...]) -> list[Version]:
        allow_pre = self._allow_prereleases or any(
            c.specifiers.mentions_prerelease for c in constraints
        )
        return [
            version
            for version in self._available(name)
            if (allow_pre or not version.is_prerelease)
            and all(c.specifiers.allows(version) for c in constraints)
        ]

    def _search(
        self,
        pins: dict[str, Version],
        constraints: _Constraints,
        conflicts: list[Conflict],
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        candidates = self._candidates(name, constraints[name])
        if not candidates:
            conflicts.append(Conflict(name, constraints[name], self._available(name)))
            return None
        for version in candidates:
            pinned = {**pins, name: version}
            extended = dict(constraints)
            clash = None
            for dep, specs in sorted(self._index[name][version].items()):
                constraint = Constraint(dep, specs, f"{name} {version}")
                extended[dep] = (*extended.get(dep, ()), constraint)
                if dep in pinned and not specs.allows(pinned[dep]):
                    clash = Conflict(dep, extended[dep], self._available(dep), pinned[dep])
                    break
            if clash is not None:
                conflicts.append(clash)
                continue
            result = self._search(pinned, extended, conflicts)
            if result is not None:
                return result
        return None


def resolve(
    requirements: Mapping[str, str], index: Index, *, allow_prereleases: bool = False
) -> dict[str, Version]:
    """Convenience wrapper around :meth:`Resolver.resolve`."""
    return Resolver(index, allow_prereleases=allow_prereleases).resolve(requirements)
