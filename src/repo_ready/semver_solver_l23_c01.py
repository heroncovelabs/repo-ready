"""PEP 440 version parsing, specifier evaluation and backtracking resolution.

Only the Python standard library is used.  The module provides:

* :class:`Version`, a parsed PEP 440 version (epoch, release, pre-, post-,
  dev-release and local segments) with total ordering;
* :class:`Specifier` and :class:`SpecifierSet`, evaluating the ``==``,
  ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=`` operators (``==``/``!=``
  also accept a trailing ``.*`` prefix match);
* :func:`resolve`, a deterministic backtracking resolver that selects the
  highest compatible version of every package reachable from the root
  requirements, raising :class:`ResolutionError` with human-readable conflict
  explanations when the constraints cannot be satisfied.

The package index handed to :func:`resolve` maps each package name to its
available versions, and each version to its dependencies::

    {"app": {"1.0": {"lib": ">=2,<3"}}, "lib": {"2.0": {}, "2.1": {}}}

Pre-releases are only selected when a specifier explicitly names one, as
PEP 440 recommends.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "InvalidSpecifier",
    "InvalidVersion",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "resolve",
]

PackageIndex = Mapping[str, Mapping[str, Mapping[str, str]]]

_VERSION_RE = re.compile(
    r"""
    v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_tag>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_num>\d+)?)?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?:post|rev|r)[-_.]?(?P<post_num>\d+)?(?P<post_tag>))?
    (?:[-_.]?(?P<dev_tag>dev)[-_.]?(?P<dev_num>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    """,
    re.VERBOSE,
)
_PRE_TAGS = {"a": "a", "alpha": "a", "b": "b", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc", "rc": "rc"}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_SPECIFIER_RE = re.compile(r"\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a string is not a valid version specifier."""


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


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
    _key: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_key", self._sort_key())

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.fullmatch(text.strip().lower())
        if match is None:
            raise InvalidVersion(f"invalid version: {text!r}")
        pre = None
        if match["pre_tag"]:
            pre = (_PRE_TAGS[match["pre_tag"]], int(match["pre_num"] or 0))
        post = None
        if match["post_implicit"] is not None:
            post = int(match["post_implicit"])
        elif match["post_tag"] is not None:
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
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    def _sort_key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is not None:
            pre: tuple = (_PRE_RANK[self.pre[0]], self.pre[1])
        elif self.post is None and self.dev is not None:
            pre = (-1, 0)  # 1.0.dev0 sorts before 1.0a0
        else:
            pre = (math.inf, 0)
        post = -1 if self.post is None else self.post
        dev = math.inf if self.dev is None else self.dev
        local: tuple = ()
        if self.local is not None:
            local = tuple((1, int(part), "") if part.isdigit() else (0, 0, part) for part in self.local.split("."))
        return (self.epoch, tuple(release), pre, post, dev, local)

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
            text += f"+{self.local}"
        return text


def _padded(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * (length - len(release))


@dataclass(frozen=True)
class Specifier:
    """A single ``<operator><version>`` clause such as ``>=1.2``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.fullmatch(text)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        op, version = match["op"], match["version"]
        wildcard = version.endswith(".*")
        if wildcard and op not in ("==", "!="):
            raise InvalidSpecifier(f"wildcard only allowed with == or !=: {text!r}")
        try:
            parsed = Version.parse(version[:-2] if wildcard else version)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid specifier: {text!r}") from exc
        if wildcard and parsed != Version(parsed.epoch, parsed.release):
            raise InvalidSpecifier(f"wildcard prefix must be a release number: {text!r}")
        if op == "~=" and len(parsed.release) < 2:
            raise InvalidSpecifier(f"~= requires at least two release segments: {text!r}")
        return cls(op, version)

    @property
    def is_wildcard(self) -> bool:
        return self.version.endswith(".*")

    @property
    def target(self) -> Version:
        return Version.parse(self.version[:-2] if self.is_wildcard else self.version)

    def contains(self, version: Version) -> bool:
        """Return whether ``version`` satisfies this clause (pre-release policy aside)."""
        target = self.target
        if self.operator == "==":
            return self._equal(version, target)
        if self.operator == "!=":
            return not self._equal(version, target)
        if self.operator == "~=":
            prefix = Version(target.epoch, target.release[:-1])
            return version >= target and self._prefix_match(version, prefix)
        candidate = version.public
        if self.operator == ">=":
            return candidate >= target
        if self.operator == "<=":
            return candidate <= target
        if self.operator == ">":
            # >1.0 must not match 1.0.post1 unless the target itself is a post-release.
            if candidate.post is not None and target.post is None and _same_release(candidate, target):
                return False
            return candidate > target
        # <1.0 must not match 1.0rc1 unless the target itself is a pre-release.
        if candidate.is_prerelease and not target.is_prerelease and _same_release(candidate, target):
            return False
        return candidate < target

    def _equal(self, version: Version, target: Version) -> bool:
        if self.is_wildcard:
            return self._prefix_match(version, target)
        if target.local is None:
            return version.public == target
        return version == target

    @staticmethod
    def _prefix_match(version: Version, prefix: Version) -> bool:
        if version.epoch != prefix.epoch:
            return False
        length = len(prefix.release)
        return _padded(version.release, length)[:length] == prefix.release

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


def _same_release(left: Version, right: Version) -> bool:
    length = max(len(left.release), len(right.release))
    return left.epoch == right.epoch and _padded(left.release, length) == _padded(right.release, length)


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        parts = [part for part in text.split(",") if part.strip()]
        return cls(tuple(Specifier.parse(part) for part in parts))

    @property
    def allows_prereleases(self) -> bool:
        return any(spec.target.is_prerelease for spec in self.specifiers if spec.operator != "!=")

    def contains(self, version: Version | str, prereleases: bool | None = None) -> bool:
        """Return whether ``version`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or, when it is
        ``None``, one of the clauses explicitly names a pre-release.
        """
        if isinstance(version, str):
            version = Version.parse(version)
        allow_pre = self.allows_prereleases if prereleases is None else prereleases
        if version.is_prerelease and not allow_pre:
            return False
        return all(spec.contains(version) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers) or "*"


class ResolutionError(Exception):
    """Raised when no assignment of versions satisfies every constraint."""

    def __init__(self, conflicts: Iterable[str]) -> None:
        self.conflicts = tuple(conflicts)
        lines = "\n".join(f"  - {conflict}" for conflict in self.conflicts)
        super().__init__(f"unable to resolve dependencies:\n{lines}")


@dataclass(frozen=True)
class _Constraint:
    specifiers: SpecifierSet
    origin: str

    def describe(self) -> str:
        return f"{self.specifiers} (required by {self.origin})"


class _Resolver:
    def __init__(self, index: PackageIndex) -> None:
        self._index: dict[str, dict[Version, dict[str, SpecifierSet]]] = {}
        for name, releases in index.items():
            versions = self._index.setdefault(normalize_name(name), {})
            for version, dependencies in releases.items():
                versions[Version.parse(version)] = {
                    normalize_name(dep): SpecifierSet.parse(spec) for dep, spec in dependencies.items()
                }
        self.conflicts: list[str] = []

    def _record(self, message: str) -> None:
        if message not in self.conflicts:
            self.conflicts.append(message)

    def search(
        self,
        selected: dict[str, Version],
        constraints: dict[str, tuple[_Constraint, ...]],
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in selected)
        if not pending:
            return selected
        name = pending[0]
        requirements = constraints[name]
        wanted = ", ".join(constraint.describe() for constraint in requirements)
        if name not in self._index:
            self._record(f"package '{name}' is not available in the index; needed for {wanted}")
            return None
        available = sorted(self._index[name], reverse=True)
        candidates = [v for v in available if all(c.specifiers.contains(v) for c in requirements)]
        if not candidates:
            listed = ", ".join(str(v) for v in available) or "none"
            self._record(f"no version of '{name}' satisfies {wanted}; available versions: {listed}")
            return None
        for version in candidates:
            origin = f"{name}=={version}"
            extended = dict(constraints)
            clash = None
            for dependency, specifiers in sorted(self._index[name][version].items()):
                if dependency in selected and not specifiers.contains(selected[dependency], prereleases=True):
                    clash = (
                        f"{origin} requires {dependency}{specifiers}, "
                        f"but {dependency}=={selected[dependency]} is already selected"
                    )
                    break
                extended[dependency] = extended.get(dependency, ()) + (_Constraint(specifiers, origin),)
            if clash is not None:
                self._record(clash)
                continue
            result = self.search({**selected, name: version}, extended)
            if result is not None:
                return result
        return None


def resolve(requirements: Mapping[str, str], index: PackageIndex) -> dict[str, Version]:
    """Select the highest compatible version of every reachable package.

    ``requirements`` maps root package names to specifier strings (``""``
    accepts any version).  Packages are decided in name order and candidate
    versions are tried from highest to lowest, backtracking whenever a choice
    leads to an unsatisfiable constraint, so the result is deterministic.

    Returns a mapping of normalised package names to selected versions, sorted
    by name.  Raises :class:`ResolutionError` listing every conflict met during
    the search when no solution exists.
    """
    resolver = _Resolver(index)
    roots = {
        normalize_name(name): (_Constraint(SpecifierSet.parse(spec), "root"),)
        for name, spec in requirements.items()
    }
    result = resolver.search({}, roots)
    if result is None:
        raise ResolutionError(resolver.conflicts)
    return dict(sorted(result.items()))
