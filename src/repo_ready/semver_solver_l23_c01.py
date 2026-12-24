"""Deterministic PEP 440 version constraint solver, built on the stdlib only.

:class:`Version` parses and orders PEP 440 versions (epoch, release,
pre/post/dev segments and local labels).  :class:`Specifier` evaluates a
single clause (``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<``, ``~=``, with
``==X.*`` / ``!=X.*`` prefix matching) and :class:`SpecifierSet` a comma
separated conjunction of clauses.  Pre-releases only match a set that names
a pre-release itself, as PEP 440 requires.

:func:`resolve` performs a backtracking search over a package index that maps
each package to its available versions and their requirements.  Packages are
pinned in name order and each one tries its highest compatible version first,
so the outcome depends only on the inputs.  When no assignment satisfies every
constraint a :class:`ResolutionError` lists each conflict met during the
search together with the requirement that introduced every clause.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import total_ordering

__all__ = [
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "parse_requirement",
    "resolve",
]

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
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_SPECIFIER_RE = re.compile(r"^\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)\s*$")
_REQUIREMENT_RE = re.compile(r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?P<spec>[^;\[]*)$")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


def canonicalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version ordered by the PEP 440 sort rules."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] | None = None

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse ``text``; raise ``ValueError`` if it is not a PEP 440 version."""
        match = _VERSION_RE.match(text)
        if match is None:
            raise ValueError(f"invalid PEP 440 version: {text!r}")
        pre = None
        if match["pre_l"]:
            letter = match["pre_l"].lower()
            pre = (_PRE_ALIASES.get(letter, letter), int(match["pre_n"] or 0))
        post = None
        if match["post_n1"]:
            post = int(match["post_n1"])
        elif match["post_l"]:
            post = int(match["post_n2"] or 0)
        local = None
        if match["local"]:
            local = tuple(
                int(part) if part.isdigit() else part.lower()
                for part in _NAME_SEPARATOR_RE.split(match["local"])
            )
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

    def _key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # (0,) sorts before and (2,) after any concrete (1, value) segment.
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (0,)
        elif self.pre is None:
            pre_key = (2,)
        else:
            pre_key = (1, *self.pre)
        post_key = (0,) if self.post is None else (1, self.post)
        dev_key = (2,) if self.dev is None else (1, self.dev)
        if self.local is None:
            local_key: tuple = (0,)
        else:
            local_key = (1, tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local))
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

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
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        """Parse one clause; raise ``ValueError`` when it is malformed."""
        match = _SPECIFIER_RE.match(text)
        if match is None:
            raise ValueError(f"invalid version specifier: {text!r}")
        op, raw = match["op"], match["version"]
        wildcard = raw.endswith(".*")
        if wildcard:
            if op not in ("==", "!="):
                raise ValueError(f"wildcard is only allowed with == and !=: {text!r}")
            raw = raw[:-2]
        version = Version.parse(raw)
        if wildcard and (version.is_prerelease or version.is_postrelease or version.local is not None):
            raise ValueError(f"wildcard must follow a release prefix: {text!r}")
        if op == "~=" and (len(version.release) < 2 or version.local is not None):
            raise ValueError(f"~= needs at least two release segments and no local label: {text!r}")
        if version.local is not None and op not in ("==", "!="):
            raise ValueError(f"local versions are only allowed with == and !=: {text!r}")
        return cls(op, version, wildcard)

    def contains(self, candidate: Version) -> bool:
        """Return whether ``candidate`` satisfies this clause."""
        spec = self.version
        if self.operator in ("==", "!="):
            if self.wildcard:
                matched = _has_prefix(candidate, spec.epoch, spec.release)
            elif spec.local is None:
                matched = candidate.public == spec
            else:
                matched = candidate == spec
            return matched if self.operator == "==" else not matched
        public = candidate.public
        if self.operator == "~=":
            return public >= spec and _has_prefix(candidate, spec.epoch, spec.release[:-1])
        if self.operator == ">=":
            return public >= spec
        if self.operator == "<=":
            return public <= spec
        if self.operator == "<":
            # <V never admits pre-releases of V itself unless V is one.
            excluded = candidate.is_prerelease and not spec.is_prerelease and candidate.base == spec.base
            return public < spec and not excluded
        # >V never admits post-releases of V itself unless V is one.
        excluded = candidate.is_postrelease and not spec.is_postrelease and candidate.base == spec.base
        return public > spec and not excluded

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


def _has_prefix(candidate: Version, epoch: int, prefix: tuple[int, ...]) -> bool:
    release = candidate.release + (0,) * max(0, len(prefix) - len(candidate.release))
    return candidate.epoch == epoch and release[: len(prefix)] == prefix


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of :class:`Specifier` clauses; empty matches any final release."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [clause for clause in text.split(",") if clause.strip()]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    def contains(self, candidate: Version, *, prereleases: bool | None = None) -> bool:
        """Return whether ``candidate`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it is
        ``None``, some clause names a pre-release version.
        """
        if prereleases is None:
            prereleases = any(spec.version.is_prerelease for spec in self.specifiers)
        if candidate.is_prerelease and not prereleases:
            return False
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Requirement:
    """A canonical project name with the versions it accepts."""

    name: str
    specifier: SpecifierSet

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


def parse_requirement(text: str) -> Requirement:
    """Parse ``"name<specifiers>"`` such as ``"Foo_Bar>=1.0,<2"``."""
    match = _REQUIREMENT_RE.match(text)
    if match is None:
        raise ValueError(f"invalid requirement: {text!r}")
    return Requirement(canonicalize_name(match["name"]), SpecifierSet.parse(match["spec"]))


class ResolutionError(Exception):
    """Raised when no set of pins satisfies all constraints."""

    def __init__(self, conflicts: Iterable[str]) -> None:
        self.conflicts = sorted(set(conflicts))
        lines = "\n".join(f"  - {conflict}" for conflict in self.conflicts)
        super().__init__(f"unsatisfiable dependency constraints:\n{lines}")


# A constraint pairs the accepted versions with who asked for them.
_Constraint = tuple[SpecifierSet, str]
PackageIndex = Mapping[str, Mapping[str, Iterable[str]]]


def resolve(
    requirements: Iterable[str],
    index: PackageIndex,
    *,
    max_steps: int = 10_000,
) -> dict[str, Version]:
    """Pin every package reachable from ``requirements`` to one version.

    ``index`` maps project name -> version string -> requirement strings of
    that release.  The highest version compatible with all constraints
    collected so far is tried first; on a dead end the search backtracks to
    the previous choice.  Returns canonical name -> pinned version, sorted by
    name.  Raises :class:`ResolutionError` explaining the conflicts when no
    solution exists or the search exceeds ``max_steps`` pin attempts.
    """
    packages: dict[str, list[tuple[Version, tuple[Requirement, ...]]]] = {}
    for name, releases in index.items():
        parsed = [
            (Version.parse(version), tuple(parse_requirement(dep) for dep in deps))
            for version, deps in releases.items()
        ]
        packages[canonicalize_name(name)] = sorted(parsed, key=lambda item: item[0], reverse=True)

    root: dict[str, tuple[_Constraint, ...]] = {}
    for text in requirements:
        requirement = parse_requirement(text)
        root[requirement.name] = root.get(requirement.name, ()) + ((requirement.specifier, "root"),)

    conflicts: set[str] = set()
    steps = 0

    def search(
        pins: dict[str, Version], constraints: dict[str, tuple[_Constraint, ...]]
    ) -> dict[str, Version] | None:
        nonlocal steps
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        if name not in packages:
            conflicts.add(f"{name}: not found in the package index (required by {_sources(constraints[name])})")
            return None
        candidates = [
            (version, deps)
            for version, deps in packages[name]
            if all(spec.contains(version) for spec, _ in constraints[name])
        ]
        if not candidates:
            conflicts.add(_explain(name, constraints[name], packages[name]))
            return None
        for version, deps in candidates:
            steps += 1
            if steps > max_steps:
                raise ResolutionError([f"search aborted after {max_steps} steps", *conflicts])
            source = f"{name}=={version}"
            new_pins = {**pins, name: version}
            new_constraints = dict(constraints)
            clash = None
            for dep in deps:
                new_constraints[dep.name] = new_constraints.get(dep.name, ()) + ((dep.specifier, source),)
                pinned = new_pins.get(dep.name)
                if clash is None and pinned is not None and not dep.specifier.contains(pinned, prereleases=True):
                    clash = f"{dep.name}: {source} requires {dep}, but {dep.name}=={pinned} is already pinned"
            if clash is not None:
                conflicts.add(clash)
                continue
            result = search(new_pins, new_constraints)
            if result is not None:
                return result
        return None

    solution = search({}, root)
    if solution is None:
        raise ResolutionError(conflicts)
    return dict(sorted(solution.items()))


def _sources(constraints: tuple[_Constraint, ...]) -> str:
    return ", ".join(sorted({source for _, source in constraints}))


def _explain(
    name: str,
    constraints: tuple[_Constraint, ...],
    releases: list[tuple[Version, tuple[Requirement, ...]]],
) -> str:
    clauses = sorted({f"{spec or '*'} (required by {source})" for spec, source in constraints})
    available = ", ".join(str(version) for version, _ in reversed(releases)) or "none"
    return f"{name}: no version satisfies {'; '.join(clauses)}; available: {available}"
