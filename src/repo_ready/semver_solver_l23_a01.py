"""Deterministic PEP 440 version constraint solver (stdlib only).

The module provides three layers:

* :class:`Version` parses and orders PEP 440 versions (epoch, release,
  ``a``/``b``/``rc`` pre-releases, ``.postN``, ``.devN`` and ``+local``).
* :class:`Specifier` / :class:`SpecifierSet` evaluate the ``==``, ``!=``,
  ``>=``, ``<=``, ``>``, ``<`` and ``~=`` operators (including ``==X.*``
  prefix matching).  Pre-releases only match when a clause names one.
* :func:`resolve` performs backtracking resolution over a package index,
  always trying the highest compatible version first and raising
  :class:`ResolutionError` with readable conflict explanations when the
  constraints cannot be satisfied.

The package index passed to :func:`resolve` maps each package name to its
available versions, and each version to the requirement strings it depends
on, e.g. ``{"a": {"1.0": ["b>=2"]}, "b": {"2.0": []}}``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "Conflict",
    "InvalidRequirement",
    "InvalidSpecifier",
    "InvalidVersion",
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_tag>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_num>\d+)?)?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?P<post_tag>post|rev|r)[-_.]?(?P<post_num>\d+)?)?
    (?:[-_.]?(?P<dev_tag>dev)[-_.]?(?P<dev_num>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE,
)
_PRE_TAGS = {"alpha": "a", "a": "a", "beta": "b", "b": "b", "c": "rc", "pre": "rc", "preview": "rc", "rc": "rc"}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_SPECIFIER_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)")
_REQUIREMENT_RE = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*(?P<specs>.*)"
)
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a version specifier clause cannot be parsed."""


class InvalidRequirement(ValueError):
    """Raised when a requirement string cannot be parsed."""


def canonicalize_name(name: str) -> str:
    """Normalise a distribution name per PEP 503 (``Foo_Bar`` -> ``foo-bar``)."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@dataclass(frozen=True, order=False)
class Version:
    """A parsed PEP 440 version, totally ordered by PEP 440 rules."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: str | None = None
    _key: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_key", self._compute_key())

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.fullmatch(text.strip().lower())
        if match is None:
            raise InvalidVersion(f"invalid PEP 440 version: {text!r}")
        pre = None
        if match["pre_tag"]:
            pre = (_PRE_TAGS[match["pre_tag"]], int(match["pre_num"] or 0))
        post = None
        if match["post_implicit"]:
            post = int(match["post_implicit"])
        elif match["post_tag"]:
            post = int(match["post_num"] or 0)
        dev = int(match["dev_num"] or 0) if match["dev_tag"] else None
        local = _NAME_SEPARATOR_RE.sub(".", match["local"]) if match["local"] else None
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
        """This version without its local segment."""
        if self.local is None:
            return self
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    def _compute_key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # Sort order within a release: X.devN < X.aN < X.bN < X.rcN < X < X.postN.
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key = (0, 0, 0)
        elif self.pre is None:
            pre_key = (2, 0, 0)
        else:
            pre_key = (1, _PRE_RANK[self.pre[0]], self.pre[1])
        post_key = (0, 0) if self.post is None else (1, self.post)
        dev_key = (1, 0) if self.dev is None else (0, self.dev)
        local_key: tuple = ()
        if self.local is not None:
            local_key = tuple(
                (1, int(part), "") if part.isdigit() else (0, 0, part) for part in self.local.split(".")
            )
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __hash__(self) -> int:
        return hash(self._key)

    def __lt__(self, other: Version) -> bool:
        return self._key < other._key

    def __le__(self, other: Version) -> bool:
        return self._key <= other._key

    def __gt__(self, other: Version) -> bool:
        return self._key > other._key

    def __ge__(self, other: Version) -> bool:
        return self._key >= other._key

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
            text += f"+{self.local}"
        return text


def _release_prefix_matches(version: Version, epoch: int, prefix: tuple[int, ...]) -> bool:
    padded = version.release + (0,) * max(0, len(prefix) - len(version.release))
    return version.epoch == epoch and padded[: len(prefix)] == prefix


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` clause such as ``~=1.4.2``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text.strip())
        if match is None:
            raise InvalidSpecifier(f"invalid version specifier: {text!r}")
        op, version = match["op"], match["version"]
        if version.endswith(".*"):
            if op not in ("==", "!="):
                raise InvalidSpecifier(f"wildcard only allowed with == or !=: {text!r}")
            Version.parse(version[:-2])
        else:
            parsed = Version.parse(version)
            if op == "~=" and len(parsed.release) < 2:
                raise InvalidSpecifier(f"~= needs at least two release segments: {text!r}")
        return cls(op, version)

    @property
    def is_wildcard(self) -> bool:
        return self.version.endswith(".*")

    @property
    def mentions_prerelease(self) -> bool:
        return Version.parse(self.version.removesuffix(".*")).is_prerelease

    def contains(self, version: Version) -> bool:
        if self.is_wildcard:
            target = Version.parse(self.version[:-2])
            matched = _release_prefix_matches(version, target.epoch, target.release)
            return matched if self.operator == "==" else not matched
        target = Version.parse(self.version)
        candidate = version if target.local is not None else version.public
        if self.operator == "==":
            return candidate == target
        if self.operator == "!=":
            return candidate != target
        if self.operator == ">=":
            return candidate >= target
        if self.operator == "<=":
            return candidate <= target
        if self.operator == ">":
            # ">V" excludes post-releases of V unless V is itself a post-release.
            if target.post is None and candidate.post is not None and _same_base(candidate, target):
                return False
            return candidate > target
        if self.operator == "<":
            # "<V" excludes pre-releases of V unless V is itself a pre-release.
            if not target.is_prerelease and candidate.is_prerelease and _same_base(candidate, target):
                return False
            return candidate < target
        # "~=X.Y.Z" means ">=X.Y.Z, ==X.Y.*".
        return candidate >= target and _release_prefix_matches(candidate, target.epoch, target.release[:-1])

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


def _same_base(left: Version, right: Version) -> bool:
    return Version(left.epoch, left.release) == Version(right.epoch, right.release)


@dataclass(frozen=True)
class SpecifierSet:
    """A comma-separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [clause for clause in text.split(",") if clause.strip()]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    def contains(self, version: Version | str, prereleases: bool | None = None) -> bool:
        """Return whether ``version`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it
        is ``None``, some clause itself names a pre-release.
        """
        if isinstance(version, str):
            version = Version.parse(version)
        if prereleases is None:
            prereleases = any(spec.mentions_prerelease for spec in self.specifiers)
        if version.is_prerelease and not prereleases:
            return False
        return all(spec.contains(version) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class Requirement:
    """A dependency on ``name`` restricted by ``specifier``."""

    name: str
    specifier: SpecifierSet

    @classmethod
    def parse(cls, text: str) -> Requirement:
        body = text.split(";", 1)[0].strip()
        match = _REQUIREMENT_RE.fullmatch(body)
        if match is None:
            raise InvalidRequirement(f"invalid requirement: {text!r}")
        try:
            specifier = SpecifierSet.parse(match["specs"])
        except (InvalidSpecifier, InvalidVersion) as exc:
            raise InvalidRequirement(f"invalid requirement {text!r}: {exc}") from exc
        return cls(canonicalize_name(match["name"]), specifier)

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


@dataclass(frozen=True)
class Conflict:
    """A package for which no available version satisfies the constraints."""

    package: str
    constraints: tuple[tuple[str, str], ...]  # (required_by, requirement)
    available: tuple[str, ...]

    def explain(self) -> str:
        if not self.available:
            reason = "no versions are available"
        else:
            reason = "no version satisfies all constraints"
        lines = [f"{self.package}: {reason}"]
        lines.extend(f"  - {requirement} (required by {origin})" for origin, requirement in self.constraints)
        if self.available:
            lines.append(f"  available versions: {', '.join(self.available)}")
        return "\n".join(lines)


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied simultaneously."""

    def __init__(self, conflicts: Sequence[Conflict]) -> None:
        self.conflicts = tuple(conflicts)
        details = "\n".join(conflict.explain() for conflict in self.conflicts)
        super().__init__(f"unable to resolve dependencies:\n{details}")


_Constraints = dict[str, tuple[tuple[str, Requirement], ...]]


class _Resolver:
    def __init__(self, index: Mapping[str, Mapping[str, Sequence[str]]]) -> None:
        self._versions: dict[str, list[tuple[Version, tuple[Requirement, ...]]]] = {}
        for name, releases in index.items():
            entries = [
                (Version.parse(version), tuple(Requirement.parse(dep) for dep in deps))
                for version, deps in releases.items()
            ]
            entries.sort(key=lambda entry: entry[0], reverse=True)
            self._versions[canonicalize_name(name)] = entries
        self._conflicts: dict[Conflict, None] = {}

    def resolve(self, requirements: Sequence[str]) -> dict[str, Version]:
        constraints: _Constraints = {}
        pending: list[str] = []
        for text in requirements:
            requirement = Requirement.parse(text)
            constraints[requirement.name] = constraints.get(requirement.name, ()) + (("<root>", requirement),)
            if requirement.name not in pending:
                pending.append(requirement.name)
        result = self._solve({}, constraints, pending)
        if result is None:
            raise ResolutionError(list(self._conflicts))
        return dict(sorted(result.items()))

    def _record_conflict(self, name: str, constraints: _Constraints) -> None:
        conflict = Conflict(
            package=name,
            constraints=tuple(sorted((origin, str(req)) for origin, req in constraints.get(name, ()))),
            available=tuple(str(version) for version, _ in self._versions.get(name, [])),
        )
        self._conflicts.setdefault(conflict, None)

    def _solve(
        self, pinned: dict[str, Version], constraints: _Constraints, pending: list[str]
    ) -> dict[str, Version] | None:
        if not pending:
            return pinned
        name, rest = pending[0], pending[1:]
        found_candidate = False
        for version, deps in self._versions.get(name, []):
            if not all(req.specifier.contains(version) for _, req in constraints[name]):
                continue
            found_candidate = True
            origin = f"{name}=={version}"
            new_constraints = dict(constraints)
            new_pending = list(rest)
            broken = None
            for dep in deps:
                new_constraints[dep.name] = new_constraints.get(dep.name, ()) + ((origin, dep),)
                if dep.name in pinned or dep.name == name:
                    chosen = version if dep.name == name else pinned[dep.name]
                    if not dep.specifier.contains(chosen, prereleases=True):
                        broken = dep.name
                elif dep.name not in new_pending:
                    new_pending.append(dep.name)
            if broken is not None:
                self._record_conflict(broken, new_constraints)
                continue
            result = self._solve({**pinned, name: version}, new_constraints, new_pending)
            if result is not None:
                return result
        if not found_candidate:
            self._record_conflict(name, constraints)
        return None


def resolve(
    requirements: Sequence[str], index: Mapping[str, Mapping[str, Sequence[str]]]
) -> dict[str, Version]:
    """Resolve ``requirements`` against ``index`` and return ``name -> Version``.

    Packages are decided breadth-first in discovery order; for each one the
    highest version satisfying every accumulated constraint is tried first,
    backtracking to lower versions when a transitive conflict appears.  The
    result is sorted by canonical package name.

    Raises :class:`ResolutionError` listing every distinct conflict met while
    exploring the search space when no consistent assignment exists.
    """
    return _Resolver(index).resolve(requirements)
