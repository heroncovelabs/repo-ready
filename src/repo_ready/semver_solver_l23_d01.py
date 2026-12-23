"""PEP 440 version constraints and a deterministic backtracking resolver.

Only the Python standard library is used.  The module provides:

* :class:`Version` -- parsing and PEP 440 ordering of versions such as
  ``1!2.0.post1``, ``1.0rc2``, ``2.0.dev3`` or ``1.0+local.7``;
* :class:`Specifier` / :class:`SpecifierSet` -- the ``==``, ``!=``, ``>=``,
  ``<=``, ``>``, ``<`` and ``~=`` operators, including ``==X.*`` prefix
  matching and the PEP 440 pre-release exclusion rules;
* :func:`resolve` -- a backtracking resolver over an in-memory package index
  that picks the highest compatible version of every package in the
  transitive graph, raising :class:`ResolutionError` with an explanation of
  each conflict when the requirements cannot be satisfied.

Packages are always visited in name order and candidates in descending
version order, so results and error messages are deterministic.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "Conflict",
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "resolve",
]

PackageIndex = Mapping[str, Mapping[str, Iterable[str]]]
"""Package name -> version string -> requirement strings of that release."""

ROOT = "root"

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n>\d+)?)?
    (?P<dev>[-_.]?dev[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_SPECIFIER_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)")
_REQUIREMENT_RE = re.compile(r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?P<spec>.*)")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


def canonicalize_name(name: str) -> str:
    """Normalise a project name per PEP 503 (``Foo_Bar`` -> ``foo-bar``)."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@functools.total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; equality and ordering follow PEP 440."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] | None = None

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.fullmatch(text.strip().lower())
        if match is None:
            raise ValueError(f"invalid PEP 440 version: {text!r}")
        pre = None
        if match["pre_l"]:
            pre = (_PRE_ALIASES.get(match["pre_l"], match["pre_l"]), int(match["pre_n"] or 0))
        post = None
        if match["post_implicit"]:
            post = int(match["post_implicit"])
        elif match["post_l"]:
            post = int(match["post_n"] or 0)
        local = None
        if match["local"]:
            local = tuple(
                int(part) if part.isdigit() else part
                for part in _NAME_SEPARATOR_RE.split(match["local"])
            )
        return cls(
            epoch=int(match["epoch"] or 0),
            release=tuple(int(part) for part in match["release"].split(".")),
            pre=pre,
            post=post,
            dev=int(match["dev_n"] or 0) if match["dev"] else None,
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
    def base(self) -> Version:
        """Only the epoch and release segment, e.g. ``1.0`` for ``1.0rc1``."""
        return Version(self.epoch, self.release)

    def _key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # Dev-only releases sort before pre-releases, finals after them.
        if self.pre is not None:
            pre: tuple[int, int, int] = (1, _PRE_RANK[self.pre[0]], self.pre[1])
        elif self.dev is not None and self.post is None:
            pre = (0, 0, 0)
        else:
            pre = (2, 0, 0)
        post = (0, 0) if self.post is None else (1, self.post)
        dev = (1, 0) if self.dev is None else (0, self.dev)
        # Numeric local segments sort after alphanumeric ones.
        local = tuple(
            (1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local or ()
        )
        return (self.epoch, tuple(release), pre, post, dev, local)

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
            text += "+" + ".".join(str(part) for part in self.local)
        return text


def _release_prefix_matches(candidate: Version, epoch: int, prefix: tuple[int, ...]) -> bool:
    padded = candidate.release + (0,) * max(0, len(prefix) - len(candidate.release))
    return candidate.epoch == epoch and padded[: len(prefix)] == prefix


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``==2.*``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text.strip())
        if match is None:
            raise ValueError(f"invalid version specifier: {text!r}")
        spec = cls(match["op"], match["version"])
        target = spec.target  # raises ValueError for an invalid version
        if spec.is_wildcard:
            if spec.operator not in ("==", "!="):
                raise ValueError(f"wildcard only allowed with == or !=: {text!r}")
            if target != target.base:
                raise ValueError(f"wildcard prefix must be a plain release: {text!r}")
        elif spec.operator == "~=" and len(target.release) < 2:
            raise ValueError(f"~= needs at least two release segments: {text!r}")
        return spec

    @property
    def is_wildcard(self) -> bool:
        return self.version.endswith(".*")

    @property
    def target(self) -> Version:
        return Version.parse(self.version.removesuffix(".*"))

    def contains(self, candidate: Version) -> bool:
        """Whether ``candidate`` satisfies this clause (pre-release policy aside)."""
        target = self.target
        if self.operator in ("==", "!="):
            if self.is_wildcard:
                matched = _release_prefix_matches(candidate.public, target.epoch, target.release)
            elif target.local is None:
                matched = candidate.public == target
            else:
                matched = candidate == target
            return matched if self.operator == "==" else not matched
        public = candidate.public
        if self.operator == "~=":
            return public >= target and _release_prefix_matches(
                public, target.epoch, target.release[:-1]
            )
        if self.operator == ">=":
            return public >= target
        if self.operator == "<=":
            return public <= target
        same_base = public.base == target.base
        if self.operator == ">":
            # ">1.0" excludes 1.0.post1 unless the bound is itself a post-release.
            is_post_of_target = same_base and public.post is not None and target.post is None
            return public > target and not is_post_of_target
        # "<2.0" excludes 2.0rc1 unless the bound is itself a pre-release.
        is_pre_of_target = same_base and public.is_prerelease and not target.is_prerelease
        return public < target and not is_pre_of_target

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class SpecifierSet:
    """Comma separated clauses that must all hold; empty means "any version"."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [clause for clause in text.split(",") if clause.strip()]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    @property
    def mentions_prerelease(self) -> bool:
        return any(spec.target.is_prerelease for spec in self.specifiers)

    def contains(self, candidate: Version, prereleases: bool | None = None) -> bool:
        """Check ``candidate``; pre-releases need opting in unless a clause names one."""
        if prereleases is None:
            prereleases = self.mentions_prerelease
        if candidate.is_prerelease and not prereleases:
            return False
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Requirement:
    """A project name with an optional specifier set, e.g. ``requests>=2,<3``."""

    name: str
    specifier: SpecifierSet

    @classmethod
    def parse(cls, text: str) -> Requirement:
        match = _REQUIREMENT_RE.fullmatch(text.strip())
        if match is None:
            raise ValueError(f"invalid requirement: {text!r}")
        return cls(canonicalize_name(match["name"]), SpecifierSet.parse(match["spec"]))

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


@dataclass(frozen=True)
class Conflict:
    """Constraints on ``package`` that no ``available`` version satisfies."""

    package: str
    constraints: tuple[tuple[str, str], ...]
    """``(required_by, specifier)`` pairs in the order they were imposed."""
    available: tuple[str, ...]

    def explain(self) -> str:
        required = ", ".join(
            f"{spec or 'any version'} (required by {source})" for source, spec in self.constraints
        )
        available = ", ".join(self.available) or "none"
        return f"{self.package}: no version satisfies {required}; available: {available}"


class ResolutionError(Exception):
    """Raised when no assignment satisfies all requirements."""

    def __init__(self, conflicts: tuple[Conflict, ...]) -> None:
        self.conflicts = conflicts
        lines = "\n".join(f"  - {conflict.explain()}" for conflict in conflicts)
        super().__init__(f"unable to resolve requirements:\n{lines}")


@dataclass(frozen=True)
class _Release:
    version: Version
    dependencies: tuple[Requirement, ...]


_Constraints = dict[str, tuple[tuple[str, Requirement], ...]]


def _build_index(index: PackageIndex) -> dict[str, tuple[_Release, ...]]:
    packages: dict[str, tuple[_Release, ...]] = {}
    for name, releases in index.items():
        parsed = [
            _Release(Version.parse(version), tuple(Requirement.parse(dep) for dep in deps))
            for version, deps in releases.items()
        ]
        if len({release.version for release in parsed}) != len(parsed):
            raise ValueError(f"duplicate versions listed for {name!r}")
        key = canonicalize_name(name)
        if key in packages:
            raise ValueError(f"package {name!r} listed twice in the index")
        packages[key] = tuple(sorted(parsed, key=lambda release: release.version, reverse=True))
    return packages


def _conflict(
    name: str, constraints: tuple[tuple[str, Requirement], ...], available: Iterable[Version]
) -> Conflict:
    return Conflict(
        package=name,
        constraints=tuple((source, str(req.specifier)) for source, req in constraints),
        available=tuple(str(version) for version in available),
    )


def _search(
    pinned: dict[str, Version],
    constraints: _Constraints,
    packages: Mapping[str, tuple[_Release, ...]],
    conflicts: list[Conflict],
) -> dict[str, Version] | None:
    pending = sorted(name for name in constraints if name not in pinned)
    if not pending:
        return pinned
    name = pending[0]
    imposed = constraints[name]
    allow_pre = any(req.specifier.mentions_prerelease for _, req in imposed)
    releases = packages.get(name, ())
    candidates = [
        release
        for release in releases
        if all(req.specifier.contains(release.version, allow_pre) for _, req in imposed)
    ]
    if not candidates:
        conflicts.append(_conflict(name, imposed, (release.version for release in releases)))
        return None

    for release in candidates:
        source = f"{name} {release.version}"
        extended = dict(constraints)
        clash = None
        for dep in release.dependencies:
            extended[dep.name] = extended.get(dep.name, ()) + ((source, dep),)
            locked = pinned.get(dep.name)
            if locked is not None and not dep.specifier.contains(locked, prereleases=True):
                clash = dep.name
                break
        if clash is not None:
            conflicts.append(_conflict(clash, extended[clash], (pinned[clash],)))
            continue
        result = _search({**pinned, name: release.version}, extended, packages, conflicts)
        if result is not None:
            return result
    return None


def resolve(requirements: Iterable[str], index: PackageIndex) -> dict[str, Version]:
    """Pick the highest compatible version of every package reachable from ``requirements``.

    ``index`` maps each package to its available versions and, per version,
    the requirement strings of that release.  Returns canonical package names
    mapped to the selected versions, sorted by name.  Raises
    :class:`ResolutionError` listing every distinct conflict met while
    backtracking if no consistent selection exists.
    """
    packages = _build_index(index)
    constraints: _Constraints = {}
    for text in requirements:
        req = Requirement.parse(text)
        constraints[req.name] = constraints.get(req.name, ()) + ((ROOT, req),)
    conflicts: list[Conflict] = []
    result = _search({}, constraints, packages, conflicts)
    if result is None:
        raise ResolutionError(tuple(dict.fromkeys(conflicts)))
    return dict(sorted(result.items()))
