"""PEP 440 version parsing, constraint evaluation and backtracking resolution.

:class:`Version` parses PEP 440 versions (epoch, release, pre-, post- and
dev-releases, local labels) and orders them as PEP 440 prescribes, so
``1.0 == 1.0.0`` and ``1.0.dev1 < 1.0a1 < 1.0 < 1.0.post1``.

:class:`Specifier` evaluates one clause with the operators ``==``, ``!=``,
``>=``, ``<=``, ``>``, ``<`` and ``~=`` (``==``/``!=`` also accept a trailing
``.*`` prefix match).  :class:`SpecifierSet` combines comma separated clauses.
Pre-releases only match when a clause of the set names a pre-release itself.

:func:`resolve` selects, for every package reachable from the root
requirements, the highest version satisfying all constraints placed on it.
Packages are decided in alphabetical order and the solver backtracks to the
most recent decision whenever a choice leaves some package without a
compatible version.  When no assignment exists it raises
:class:`ResolutionError` listing every conflict it met, each naming the
competing constraints and who imposed them.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import total_ordering

__all__ = [
    "ROOT",
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "parse_requirement",
    "resolve",
]

ROOT = "<root>"

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>a|alpha|b|beta|rc|c|pre|preview)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_PHASES = {
    "a": "a",
    "alpha": "a",
    "b": "b",
    "beta": "b",
    "rc": "rc",
    "c": "rc",
    "pre": "rc",
    "preview": "rc",
}
_PHASE_RANK = {"a": 0, "b": 1, "rc": 2}
_SPEC_RE = re.compile(r"^\s*(~=|==|!=|<=|>=|<|>)\s*(\S+?)\s*$")
_NAME_RE = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(.*)$")


def canonicalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version.

    ``pre`` is ``(phase, number)`` with phase ``"a"``, ``"b"`` or ``"rc"``;
    ``post``, ``dev`` and ``local`` are ``None`` when absent.
    """

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] | None = None

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.fullmatch(text.strip())
        if match is None:
            raise ValueError(f"invalid PEP 440 version: {text!r}")
        pre = None
        if match["pre_l"]:
            pre = (_PRE_PHASES[match["pre_l"].lower()], int(match["pre_n"] or 0))
        post = None
        if match["post_n1"] is not None:
            post = int(match["post_n1"])
        elif match["post_l"]:
            post = int(match["post_n2"] or 0)
        dev = int(match["dev_n"] or 0) if match["dev_l"] else None
        local = None
        if match["local"]:
            local = tuple(
                int(part) if part.isdigit() else part.lower()
                for part in re.split(r"[-_.]", match["local"])
            )
        return cls(
            epoch=int(match["epoch"] or 0),
            release=tuple(int(part) for part in match["release"].split(".")),
            pre=pre,
            post=post,
            dev=dev,
            local=local,
        )

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    def _key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is not None:
            pre = (_PHASE_RANK[self.pre[0]], self.pre[1])
        elif self.post is None and self.dev is not None:
            pre = (-1, 0)  # 1.0.dev0 sorts before 1.0a0
        else:
            pre = (3, 0)
        post = -1 if self.post is None else self.post
        dev = (1, 0) if self.dev is None else (0, self.dev)
        # Numeric local segments sort after alphanumeric ones.
        local = tuple(
            (1, part, "") if isinstance(part, int) else (0, 0, part)
            for part in self.local or ()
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


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``==2.0.*``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPEC_RE.match(text)
        if match is None:
            raise ValueError(f"invalid version specifier: {text!r}")
        operator, version = match.groups()
        wildcard = version.endswith(".*")
        if wildcard and operator not in ("==", "!="):
            raise ValueError(f"wildcard only allowed with == or !=: {text!r}")
        parsed = Version.parse(version[:-2] if wildcard else version)
        if operator == "~=" and len(parsed.release) < 2:
            raise ValueError(f"~= needs at least two release segments: {text!r}")
        return cls(operator, version)

    @property
    def is_wildcard(self) -> bool:
        return self.version.endswith(".*")

    @property
    def target(self) -> Version:
        return Version.parse(self.version[:-2] if self.is_wildcard else self.version)

    def contains(self, candidate: Version) -> bool:
        target = self.target
        if self.operator == "==":
            return _equals(candidate, target, self.is_wildcard)
        if self.operator == "!=":
            return not _equals(candidate, target, self.is_wildcard)
        public = candidate.public
        if self.operator == ">=":
            return public >= target
        if self.operator == "<=":
            return public <= target
        if self.operator == ">":
            # >V excludes post-releases of V unless V is itself a post-release.
            if target.post is None and public.post is not None:
                if _base(public) == _base(target):
                    return False
            return public > target
        if self.operator == "<":
            # <V excludes pre-releases of V unless V is itself a pre-release.
            if not target.is_prerelease and public.is_prerelease:
                if _base(public) == _base(target):
                    return False
            return public < target
        # ~=X.Y.Z means >=X.Y.Z, ==X.Y.*
        prefix = Version(target.epoch, target.release[:-1])
        return public >= target and _equals(candidate, prefix, wildcard=True)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


def _base(version: Version) -> Version:
    return Version(version.epoch, version.release)


def _equals(candidate: Version, target: Version, wildcard: bool) -> bool:
    if wildcard:
        if candidate.epoch != target.epoch:
            return False
        size = len(target.release)
        padded = candidate.release + (0,) * max(0, size - len(candidate.release))
        return padded[:size] == target.release
    if target.local is None:
        return candidate.public == target
    return candidate == target


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [part for part in text.split(",") if part.strip()]
        return cls(tuple(Specifier.parse(part) for part in clauses))

    @property
    def allows_prereleases(self) -> bool:
        return any(spec.target.is_prerelease for spec in self.specifiers)

    def contains(self, candidate: Version, prereleases: bool | None = None) -> bool:
        """Tell whether ``candidate`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it
        is ``None``, a clause of this set names a pre-release.
        """
        if prereleases is None:
            prereleases = self.allows_prereleases
        if candidate.is_prerelease and not prereleases:
            return False
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Requirement:
    """A package name (PEP 503 normalized) with its version constraint."""

    name: str
    specifier: SpecifierSet

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


def parse_requirement(text: str) -> Requirement:
    """Parse ``"name<spec>"`` such as ``"Django>=4,<5"``; markers are ignored."""
    match = _NAME_RE.match(text.split(";", 1)[0])
    if match is None:
        raise ValueError(f"invalid requirement: {text!r}")
    name, rest = match.groups()
    return Requirement(canonicalize_name(name), SpecifierSet.parse(rest))


class ResolutionError(Exception):
    """Raised when no assignment of versions satisfies every constraint."""

    def __init__(self, conflicts: Iterable[str]) -> None:
        self.conflicts = tuple(conflicts)
        lines = ["unable to resolve dependencies:"]
        lines += [f"  - {conflict}" for conflict in self.conflicts]
        super().__init__("\n".join(lines))


# Index shape: {package: {version: {dependency: specifier}}}
PackageIndex = Mapping[str, Mapping[str, Mapping[str, str]]]
_Constraint = tuple[SpecifierSet, str]


def resolve(requirements: Iterable[str], index: PackageIndex) -> dict[str, str]:
    """Pin every package reachable from ``requirements`` using ``index``.

    ``requirements`` holds root requirement strings; ``index`` maps each
    package to its available versions and, per version, to the specifier of
    every dependency.  Returns ``{name: version}`` sorted by name with the
    version strings exactly as they appear in ``index``.
    """
    catalog = {
        canonicalize_name(name): {
            Version.parse(version): (version, {
                canonicalize_name(dep): SpecifierSet.parse(spec)
                for dep, spec in deps.items()
            })
            for version, deps in versions.items()
        }
        for name, versions in index.items()
    }
    constraints: dict[str, list[_Constraint]] = {}
    for text in requirements:
        requirement = parse_requirement(text)
        constraints.setdefault(requirement.name, []).append(
            (requirement.specifier, ROOT)
        )
    conflicts: list[str] = []
    solution = _search(catalog, {}, constraints, conflicts)
    if solution is None:
        raise ResolutionError(dict.fromkeys(conflicts))
    return {name: catalog[name][solution[name]][0] for name in sorted(solution)}


def _search(
    catalog: dict[str, dict[Version, tuple[str, dict[str, SpecifierSet]]]],
    pinned: dict[str, Version],
    constraints: dict[str, list[_Constraint]],
    conflicts: list[str],
) -> dict[str, Version] | None:
    pending = sorted(name for name in constraints if name not in pinned)
    if not pending:
        return pinned
    name = pending[0]
    available = catalog.get(name, {})
    candidates = sorted(
        (
            version
            for version in available
            if all(spec.contains(version) for spec, _ in constraints[name])
        ),
        reverse=True,
    )
    if not candidates:
        conflicts.append(_describe_exhausted(name, available, constraints[name]))
        return None
    for version in candidates:
        label, deps = available[version]
        origin = f"{name}=={label}"
        clash = next(
            (
                dep
                for dep, spec in sorted(deps.items())
                if dep in pinned and not spec.contains(pinned[dep])
            ),
            None,
        )
        if clash is not None:
            conflicts.append(
                f"{origin} requires {clash}{deps[clash]} but "
                f"{clash}=={pinned[clash]} was already selected "
                f"({_describe_origins(constraints[clash])})"
            )
            continue
        extended = {key: list(value) for key, value in constraints.items()}
        for dep, spec in deps.items():
            extended.setdefault(dep, []).append((spec, origin))
        solution = _search(catalog, {**pinned, name: version}, extended, conflicts)
        if solution is not None:
            return solution
    return None


def _describe_origins(constraints: list[_Constraint]) -> str:
    return ", ".join(
        f"{str(spec) or 'any version'} required by {origin}"
        for spec, origin in sorted(constraints, key=lambda item: (item[1], str(item[0])))
    )


def _describe_exhausted(
    name: str,
    available: Mapping[Version, tuple[str, object]],
    constraints: list[_Constraint],
) -> str:
    if not available:
        return f"{name} is not in the package index ({_describe_origins(constraints)})"
    versions = ", ".join(available[version][0] for version in sorted(available))
    return (
        f"no version of {name} satisfies {_describe_origins(constraints)}; "
        f"available: {versions}"
    )
