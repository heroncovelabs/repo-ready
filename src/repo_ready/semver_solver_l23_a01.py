"""PEP 440 version parsing, specifier evaluation and backtracking resolution.

Only the standard library is used.  The pieces are:

* :class:`Version` parses and orders PEP 440 versions (epochs, pre-, post-,
  dev-releases and local labels), normalising spellings such as ``1.0-RC1``.
* :class:`Specifier` / :class:`SpecifierSet` evaluate the ``==``, ``!=``,
  ``>=``, ``<=``, ``>``, ``<`` and ``~=`` operators (``==``/``!=`` also accept
  a trailing ``.*`` prefix wildcard).  Pre-releases only match when a clause
  names a pre-release itself or the caller opts in.
* :func:`resolve` picks the highest compatible version of every package in a
  transitive dependency graph, backtracking over older candidates when a
  later choice conflicts.  Unsatisfiable inputs raise :class:`ResolutionError`
  whose message lists each conflicting constraint and who required it.

Resolution is deterministic: packages are decided in name order and
candidates are tried from the highest version down.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "Conflict",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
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
_SPECIFIER_RE = re.compile(r"^\s*(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*$")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


def canonicalize_name(name: str) -> str:
    """Normalise a project name per PEP 503 (``Foo_Bar`` -> ``foo-bar``)."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@functools.total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; compare instances, not their strings."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[str, ...] | None = None

    @classmethod
    def parse(cls, text: str) -> Version:
        match = _VERSION_RE.match(text)
        if match is None:
            raise ValueError(f"invalid PEP 440 version: {text!r}")
        pre = None
        if match["pre_l"]:
            label = match["pre_l"].lower()
            pre = (_PRE_ALIASES.get(label, label), int(match["pre_n"] or 0))
        post = None
        if match["post_n1"] or match["post_l"]:
            post = int(match["post_n1"] or match["post_n2"] or 0)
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

    def same_release(self, other: Version) -> bool:
        """Whether both versions share epoch and release (``1.0`` == ``1.0.0``)."""
        return (self.epoch, _trim(self.release)) == (other.epoch, _trim(other.release))

    def _key(self) -> tuple[object, ...]:
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple[object, ...] = (0,)  # 1.0.dev0 sorts before 1.0a0
        elif self.pre is None:
            pre_key = (2,)
        else:
            pre_key = (1, *self.pre)
        post_key = (0,) if self.post is None else (1, self.post)
        dev_key = (1,) if self.dev is None else (0, self.dev)
        local_key = () if self.local is None else tuple(
            (1, int(part), "") if part.isdigit() else (0, 0, part) for part in self.local
        )
        return (self.epoch, _trim(self.release), pre_key, post_key, dev_key, local_key)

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
            text += "+" + ".".join(self.local)
        return text


def _trim(release: tuple[int, ...]) -> tuple[int, ...]:
    end = len(release)
    while end > 1 and release[end - 1] == 0:
        end -= 1
    return release[:end]


def _has_prefix(version: Version, epoch: int, prefix: tuple[int, ...]) -> bool:
    padded = version.release + (0,) * max(0, len(prefix) - len(version.release))
    return version.epoch == epoch and padded[: len(prefix)] == prefix


@dataclass(frozen=True)
class Specifier:
    """One ``<operator><version>`` clause such as ``>=1.2`` or ``==1.4.*``."""

    operator: str
    version: Version
    wildcard: bool = False

    @classmethod
    def parse(cls, text: str) -> Specifier:
        match = _SPECIFIER_RE.match(text)
        if match is None:
            raise ValueError(f"invalid version specifier: {text!r}")
        op, raw = match["op"], match["version"]
        wildcard = raw.endswith(".*")
        if wildcard and op not in ("==", "!="):
            raise ValueError(f"wildcard only allowed with == or !=: {text!r}")
        version = Version.parse(raw[:-2] if wildcard else raw)
        if op == "~=" and (len(version.release) < 2 or version.local is not None):
            raise ValueError(f"~= needs a public version with two or more parts: {text!r}")
        return cls(op, version, wildcard)

    def contains(self, candidate: Version) -> bool:
        spec = self.version
        if self.operator in ("==", "!="):
            if self.wildcard:
                matched = _has_prefix(candidate, spec.epoch, spec.release)
            elif spec.local is None:
                matched = candidate.public == spec
            else:
                matched = candidate == spec
            return matched == (self.operator == "==")
        public = candidate.public
        if self.operator == "~=":
            return public >= spec and _has_prefix(candidate, spec.epoch, spec.release[:-1])
        if self.operator == ">=":
            return public >= spec
        if self.operator == "<=":
            return public <= spec
        if self.operator == "<":
            # <1.0 must not admit 1.0rc1 unless the bound is a pre-release itself.
            excluded = public.is_prerelease and not spec.is_prerelease and public.same_release(spec)
            return public < spec and not excluded
        # >1.0 must not admit 1.0.post1 unless the bound is a post-release itself.
        excluded = public.post is not None and spec.post is None and public.same_release(spec)
        return public > spec and not excluded

    def __str__(self) -> str:
        return f"{self.operator}{self.version}{'.*' if self.wildcard else ''}"


@dataclass(frozen=True)
class SpecifierSet:
    """Comma separated clauses that must all hold; empty means any version."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        parts = [part for part in text.split(",") if part.strip()]
        return cls(tuple(Specifier.parse(part) for part in parts))

    def contains(self, candidate: Version, prereleases: bool | None = None) -> bool:
        """Test ``candidate``; pre-releases need opt-in or a pre-release clause."""
        if prereleases is None:
            prereleases = any(spec.version.is_prerelease for spec in self.specifiers)
        if candidate.is_prerelease and not prereleases:
            return False
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)


@dataclass(frozen=True)
class _Requirement:
    name: str
    specifier: SpecifierSet
    origin: str

    def __str__(self) -> str:
        spec = str(self.specifier) or " (any version)"
        return f"{self.name}{spec} (required by {self.origin})"


@dataclass(frozen=True)
class Conflict:
    """Constraints on ``package`` that no available version satisfies together.

    ``selected`` is set when the package was already pinned by an earlier
    decision and a newly added constraint excludes that pin.
    """

    package: str
    constraints: tuple[str, ...]
    available: tuple[str, ...]
    selected: str | None = None

    def explain(self) -> str:
        available = ", ".join(self.available) or "none"
        head = f"{self.package}: no version satisfies"
        if self.selected is not None:
            head = f"{self.package}: selected {self.selected} conflicts with"
        return f"{head} {'; '.join(self.constraints)} [available: {available}]"


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied simultaneously."""

    def __init__(self, conflicts: tuple[Conflict, ...]) -> None:
        self.conflicts = conflicts
        lines = "\n".join(f"- {conflict.explain()}" for conflict in conflicts)
        super().__init__(f"unable to resolve dependencies:\n{lines}")


Index = Mapping[str, Mapping[str, Mapping[str, str]]]


class _Resolver:
    def __init__(self, index: Index, allow_prereleases: bool) -> None:
        self._index: dict[str, dict[Version, dict[str, str]]] = {}
        for name, releases in index.items():
            versions = self._index.setdefault(canonicalize_name(name), {})
            for version, deps in releases.items():
                versions[Version.parse(version)] = dict(deps)
        self._prereleases = True if allow_prereleases else None
        self.conflicts: dict[Conflict, None] = {}

    def solve(
        self, pins: dict[str, Version], requirements: tuple[_Requirement, ...]
    ) -> dict[str, Version] | None:
        pending = sorted({req.name for req in requirements} - pins.keys())
        if not pending:
            return pins
        name = pending[0]
        applicable = [req for req in requirements if req.name == name]
        candidates = [
            version
            for version in sorted(self._index.get(name, {}), reverse=True)
            if all(req.specifier.contains(version, self._prereleases) for req in applicable)
        ]
        if not candidates:
            self._record(name, applicable)
            return None
        for version in candidates:
            origin = f"{name} {version}"
            deps = tuple(
                _Requirement(canonicalize_name(dep), SpecifierSet.parse(spec), origin)
                for dep, spec in sorted(self._index[name][version].items())
            )
            combined = requirements + deps
            if self._clashes_with_pins(pins, deps, combined):
                continue
            result = self.solve({**pins, name: version}, combined)
            if result is not None:
                return result
        return None

    def _clashes_with_pins(
        self,
        pins: Mapping[str, Version],
        deps: tuple[_Requirement, ...],
        requirements: tuple[_Requirement, ...],
    ) -> bool:
        for dep in deps:
            pinned = pins.get(dep.name)
            if pinned is not None and not dep.specifier.contains(pinned, self._prereleases):
                applicable = [req for req in requirements if req.name == dep.name]
                self._record(dep.name, applicable, selected=pinned)
                return True
        return False

    def _record(
        self, name: str, applicable: list[_Requirement], selected: Version | None = None
    ) -> None:
        conflict = Conflict(
            package=name,
            constraints=tuple(str(req) for req in applicable),
            available=tuple(str(version) for version in sorted(self._index.get(name, {}))),
            selected=None if selected is None else str(selected),
        )
        self.conflicts[conflict] = None


def resolve(
    requirements: Mapping[str, str],
    index: Index,
    *,
    allow_prereleases: bool = False,
) -> dict[str, Version]:
    """Resolve ``requirements`` against ``index`` to one version per package.

    ``requirements`` maps root package names to specifier strings (``""`` for
    any version).  ``index`` maps each package name to its available version
    strings, each mapping to that release's dependencies (name -> specifier).
    The result maps canonical package names to the selected versions, sorted
    by name.  Raises :class:`ResolutionError` explaining every conflict met
    while searching when no consistent selection exists.
    """
    resolver = _Resolver(index, allow_prereleases)
    roots = tuple(
        _Requirement(canonicalize_name(name), SpecifierSet.parse(spec), "root")
        for name, spec in sorted(requirements.items())
    )
    result = resolver.solve({}, roots)
    if result is None:
        raise ResolutionError(tuple(resolver.conflicts))
    return dict(sorted(result.items()))
