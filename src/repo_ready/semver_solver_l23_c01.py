"""Deterministic PEP 440 version parsing, constraint evaluation and dependency resolution.

``Version`` parses and orders PEP 440 versions (epochs, pre-, post- and
development releases and local labels).  ``Specifier`` evaluates a single
clause using the ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=``
operators (``==``/``!=`` also accept ``.*`` prefix wildcards) and
``SpecifierSet`` combines comma separated clauses.

``resolve`` performs a backtracking search over a package index, always
trying the highest compatible version of each package first.  Packages are
visited in name order, so the outcome depends only on the inputs.  When no
assignment satisfies every constraint a ``ResolutionError`` lists each
conflict that was encountered, naming the requirements involved and who
imposed them.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import total_ordering
from typing import Iterable, Mapping

_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?:-(?P<post_n1>[0-9]+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_SPECIFIER_RE = re.compile(r"^\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*$")
_REQUIREMENT_RE = re.compile(r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?P<spec>.*)$")
ROOT = "<root>"


def canonicalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; compare instances with the usual operators."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] | None = None

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse ``text``; raise ``ValueError`` if it is not a valid PEP 440 version."""
        match = _VERSION_RE.match(text)
        if match is None:
            raise ValueError(f"invalid version: {text!r}")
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
                int(part) if part.isdigit() else part.lower() for part in re.split(r"[-_.]", match["local"])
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
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (0, "", 0)  # 1.0.dev0 sorts before 1.0a0
        elif self.pre is None:
            pre_key = (2, "", 0)
        else:
            pre_key = (1, *self.pre)
        post_key = (0, 0) if self.post is None else (1, self.post)
        dev_key = (1, 0) if self.dev is None else (0, self.dev)
        local_key = tuple(
            (1, part, "") if isinstance(part, int) else (0, 0, part) for part in (self.local or ())
        )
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


def _prefix_match(candidate: Version, prefix: Version) -> bool:
    """Return whether ``candidate`` lies under the release prefix ``prefix`` (``==prefix.*``)."""
    size = len(prefix.release)
    padded = candidate.release + (0,) * max(0, size - len(candidate.release))
    return candidate.epoch == prefix.epoch and padded[:size] == prefix.release


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``==2.*``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        """Parse one clause; raise ``ValueError`` on unknown operators or invalid versions."""
        match = _SPECIFIER_RE.match(text)
        if match is None:
            raise ValueError(f"invalid specifier: {text!r}")
        operator, raw = match["op"], match["version"]
        wildcard = raw.endswith(".*")
        version = Version.parse(raw[:-2] if wildcard else raw)
        if wildcard and (operator not in ("==", "!=") or version.is_prerelease or version.post is not None):
            raise ValueError(f"wildcard not allowed in specifier: {text!r}")
        if version.local is not None and (wildcard or operator not in ("==", "!=")):
            raise ValueError(f"local version not allowed in specifier: {text!r}")
        if operator == "~=" and len(version.release) < 2:
            raise ValueError(f"'~=' needs at least two release segments: {text!r}")
        return cls(operator, version, wildcard)

    @property
    def mentions_prerelease(self) -> bool:
        """Whether the clause explicitly opts in to pre-releases (PEP 440 rules)."""
        return self.operator in ("==", ">=", "<=", "~=") and self.version.is_prerelease

    def contains(self, candidate: Version) -> bool:
        """Return whether ``candidate`` satisfies this clause, ignoring pre-release policy."""
        spec = self.version
        if self.operator in ("==", "!="):
            if self.wildcard:
                matched = _prefix_match(candidate.public, spec)
            elif spec.local is None:
                matched = candidate.public == spec
            else:
                matched = candidate == spec
            return matched if self.operator == "==" else not matched
        if self.operator == "~=":
            return candidate.public >= spec and _prefix_match(candidate, Version(spec.epoch, spec.release[:-1]))
        if self.operator == ">=":
            return candidate.public >= spec
        if self.operator == "<=":
            return candidate.public <= spec
        if self.operator == "<":
            if candidate.public >= spec:
                return False
            # "<2.0" must not admit 2.0 pre-releases unless the bound is one.
            return spec.is_prerelease or not candidate.is_prerelease or candidate.base != spec.base
        if candidate.public <= spec:
            return False
        # ">2.0" must not admit 2.0 post-releases or local builds of 2.0.
        if not spec.is_postrelease and candidate.is_postrelease and candidate.base == spec.base:
            return False
        return candidate.local is None or candidate.base != spec.base

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of ``Specifier`` clauses; the empty set accepts every final release."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        """Parse comma separated clauses such as ``">=1.0, !=1.3, <2"``."""
        if not text.strip():
            return cls()
        clauses = sorted((Specifier.parse(part) for part in text.split(",")), key=str)
        return cls(tuple(clauses))

    def contains(self, candidate: Version, *, prereleases: bool | None = None) -> bool:
        """Return whether ``candidate`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it is
        ``None``, some clause explicitly names a pre-release.
        """
        if prereleases is None:
            prereleases = any(spec.mentions_prerelease for spec in self.specifiers)
        if candidate.is_prerelease and not prereleases:
            return False
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Requirement:
    """A project name with an optional ``SpecifierSet``, e.g. ``requests>=2,<3``."""

    name: str
    specifier: SpecifierSet

    @classmethod
    def parse(cls, text: str) -> Requirement:
        match = _REQUIREMENT_RE.match(text)
        if match is None:
            raise ValueError(f"invalid requirement: {text!r}")
        return cls(canonicalize_name(match["name"]), SpecifierSet.parse(match["spec"]))

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


class ResolutionError(Exception):
    """Raised when no set of versions satisfies the requirements; ``conflicts`` explains why."""

    def __init__(self, conflicts: Iterable[str]) -> None:
        self.conflicts = sorted(set(conflicts))
        lines = "\n".join(f"  - {conflict}" for conflict in self.conflicts)
        super().__init__(f"unable to resolve dependencies:\n{lines}")


Index = Mapping[str, Mapping[str, Iterable[str]]]
_Constraint = tuple[Requirement, str]


def _describe(constraints: Iterable[_Constraint]) -> str:
    return ", ".join(sorted(f"{req} (required by {origin})" for req, origin in constraints))


class _Resolver:
    def __init__(self, index: Index, prereleases: bool | None, max_steps: int) -> None:
        self.packages: dict[str, list[tuple[Version, tuple[Requirement, ...]]]] = {}
        for raw_name, releases in index.items():
            name = canonicalize_name(raw_name)
            if name in self.packages:
                raise ValueError(f"duplicate package in index: {raw_name!r}")
            entries: dict[Version, tuple[Requirement, ...]] = {}
            for raw_version, deps in releases.items():
                version = Version.parse(raw_version)
                if version in entries:
                    raise ValueError(f"duplicate version {raw_version!r} for package {raw_name!r}")
                entries[version] = tuple(Requirement.parse(dep) for dep in deps)
            self.packages[name] = sorted(entries.items(), key=lambda item: item[0], reverse=True)
        self.prereleases = prereleases
        self.max_steps = max_steps
        self.steps = 0
        self.conflicts: set[str] = set()

    def search(
        self, pins: dict[str, Version], constraints: dict[str, list[_Constraint]]
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        name = pending[0]
        required = constraints[name]
        if name not in self.packages:
            self.conflicts.add(f"package {name} is not in the index; needed for {_describe(required)}")
            return None
        candidates = [
            (version, deps)
            for version, deps in self.packages[name]
            if all(req.specifier.contains(version, prereleases=self.prereleases) for req, _ in required)
        ]
        if not candidates:
            self.conflicts.add(f"no version of {name} satisfies {_describe(required)}")
            return None
        for version, deps in candidates:
            self.steps += 1
            if self.steps > self.max_steps:
                raise ResolutionError([f"gave up after {self.max_steps} resolution steps"])
            origin = f"{name}=={version}"
            selected = {**pins, name: version}
            clashes = (
                dep
                for dep in deps
                if dep.name in selected and not dep.specifier.contains(selected[dep.name], prereleases=True)
            )
            clash = next(clashes, None)
            if clash is not None:
                self.conflicts.add(
                    f"{origin} requires {clash} but {clash.name}=={selected[clash.name]} is already selected"
                    f" for {_describe(constraints.get(clash.name, []))}"
                )
                continue
            extended = {key: list(value) for key, value in constraints.items()}
            for dep in deps:
                extended.setdefault(dep.name, []).append((dep, origin))
            result = self.search(selected, extended)
            if result is not None:
                return result
        return None


def resolve(
    requirements: Iterable[str],
    index: Index,
    *,
    allow_prereleases: bool = False,
    max_steps: int = 10_000,
) -> dict[str, Version]:
    """Pick one version per package so every requirement in the transitive graph holds.

    ``index`` maps project name -> version string -> dependency requirement
    strings.  The highest compatible version is tried first and the search
    backtracks on conflicts.  Returns a name-sorted mapping of canonical
    project names to versions; raises ``ResolutionError`` explaining the
    conflicts if no solution exists (or ``max_steps`` candidates were tried)
    and ``ValueError`` for malformed input.
    """
    resolver = _Resolver(index, True if allow_prereleases else None, max_steps)
    constraints: dict[str, list[_Constraint]] = {}
    for text in requirements:
        req = Requirement.parse(text)
        constraints.setdefault(req.name, []).append((req, ROOT))
    result = resolver.search({}, constraints)
    if result is None:
        raise ResolutionError(resolver.conflicts)
    return {name: result[name] for name in sorted(result)}
