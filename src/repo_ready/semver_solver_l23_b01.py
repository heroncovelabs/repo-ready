"""Deterministic PEP 440 version constraint solver.

Three layers, all standard-library only:

* :class:`Version` parses and totally orders PEP 440 versions (epochs,
  pre-, post- and dev-releases, local labels).
* :class:`Specifier` and :class:`SpecifierSet` evaluate the comparison
  operators ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=``
  (including ``==X.*`` / ``!=X.*`` prefix matching).
* :func:`resolve` performs backtracking resolution over a package index,
  always preferring the highest compatible version, and raises
  :class:`ResolutionConflict` with a human readable explanation when the
  constraints cannot be satisfied.

Pre-releases are excluded from matching unless a specifier explicitly names a
pre-release version, mirroring the default PEP 440 behaviour.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "PackageIndex",
    "ResolutionConflict",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "resolve",
]

# name -> version string -> {dependency name: specifier string}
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
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_PRE_ORDER = {"a": 0, "b": 1, "rc": 2}
_SPECIFIER_RE = re.compile(r"(?P<op>~=|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEPARATOR_RE.sub("-", name.strip()).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version with total ordering."""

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
            letter = match["pre_l"].lower()
            pre = (_PRE_ALIASES.get(letter, letter), int(match["pre_n"] or 0))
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
    def is_postrelease(self) -> bool:
        return self.post is not None

    @property
    def public(self) -> Version:
        """This version without its local label."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    @property
    def base(self) -> Version:
        """The epoch and release segments only (no pre/post/dev/local)."""
        return Version(self.epoch, self.release)

    def _key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (-1,)  # 1.0.dev0 sorts before 1.0a0
        elif self.pre is None:
            pre_key = (1,)
        else:
            pre_key = (0, _PRE_ORDER[self.pre[0]], self.pre[1])
        post_key = (-1,) if self.post is None else (0, self.post)
        dev_key = (1,) if self.dev is None else (0, self.dev)
        local_key: tuple = ()
        if self.local is not None:
            # Numeric segments sort above alphanumeric ones.
            local_key = tuple(
                (1, part, "") if isinstance(part, int) else (0, 0, part)
                for part in self.local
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


def _padded(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * (length - len(release))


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
        spec._target()  # validate eagerly
        return spec

    @property
    def is_wildcard(self) -> bool:
        return self.version.endswith(".*")

    def _target(self) -> Version:
        text = self.version[:-2] if self.is_wildcard else self.version
        if self.is_wildcard and self.operator not in ("==", "!="):
            raise ValueError(f"wildcard only allowed with == or !=: {self}")
        target = Version.parse(text)
        if self.operator == "~=" and len(target.release) < 2:
            raise ValueError(f"~= requires at least two release segments: {self}")
        return target

    @property
    def names_prerelease(self) -> bool:
        return self._target().is_prerelease

    def contains(self, version: Version) -> bool:
        target = self._target()
        op = self.operator
        if op == "==":
            return self._equal(version, target)
        if op == "!=":
            return not self._equal(version, target)
        if op == "~=":
            prefix = Specifier("==", ".".join(map(str, target.release[:-1])) + ".*")
            return version.public >= target and prefix.contains(version)
        candidate = version.public
        if op == ">=":
            return candidate >= target
        if op == "<=":
            return candidate <= target
        if op == "<":
            # <V excludes pre-releases of V itself unless V is a pre-release.
            if not target.is_prerelease and candidate.is_prerelease and candidate.base == target.base:
                return False
            return candidate < target
        # op == ">": >V excludes post-releases of V unless V is a post-release.
        if not target.is_postrelease and candidate.base == target.base and candidate.is_postrelease:
            return False
        return candidate > target

    def _equal(self, version: Version, target: Version) -> bool:
        if self.is_wildcard:
            if version.epoch != target.epoch:
                return False
            length = len(target.release)
            return _padded(version.release, length)[:length] == target.release
        if target.local is None:
            return version.public == target
        return version == target

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class SpecifierSet:
    """A comma separated conjunction of :class:`Specifier` clauses."""

    specifiers: tuple[Specifier, ...] = field(default_factory=tuple)

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        clauses = [part for part in (p.strip() for p in text.split(",")) if part]
        return cls(tuple(Specifier.parse(clause) for clause in clauses))

    def contains(self, version: Version, prereleases: bool | None = None) -> bool:
        """Whether ``version`` satisfies every clause.

        Pre-releases only match when ``prereleases`` is true or, if it is
        ``None``, when some clause explicitly names a pre-release.
        """
        if prereleases is None:
            prereleases = any(spec.names_prerelease for spec in self.specifiers)
        if version.is_prerelease and not prereleases:
            return False
        return all(spec.contains(version) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers) or "*"


class ResolutionConflict(Exception):
    """Raised when no assignment of versions satisfies all constraints."""

    def __init__(self, explanation: str) -> None:
        super().__init__(explanation)
        self.explanation = explanation


# A constraint on a package: (who required it, the specifier set).
_Constraint = tuple[str, SpecifierSet]


def _describe(name: str, constraints: list[_Constraint]) -> str:
    clauses = ", ".join(f"{spec} (required by {source})" for source, spec in constraints)
    return f"{name}: {clauses}"


@dataclass
class _Resolver:
    index: dict[str, dict[Version, dict[str, SpecifierSet]]]
    conflicts: list[str] = field(default_factory=list)

    def solve(
        self,
        pinned: dict[str, Version],
        constraints: dict[str, list[_Constraint]],
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pinned)
        if not pending:
            return pinned
        name = pending[0]
        if name not in self.index:
            self._record(f"package {name!r} is not available in the index "
                         f"({_describe(name, constraints[name])})")
            return None
        candidates = [
            version
            for version in sorted(self.index[name], reverse=True)
            if all(spec.contains(version) for _, spec in constraints[name])
        ]
        if not candidates:
            self._record(f"no version of {name} satisfies {_describe(name, constraints[name])}")
            return None
        for version in candidates:
            source = f"{name} {version}"
            new_constraints = {key: list(value) for key, value in constraints.items()}
            consistent = True
            for dep, spec in sorted(self.index[name][version].items()):
                new_constraints.setdefault(dep, []).append((source, spec))
                chosen = pinned.get(dep)
                if chosen is not None and not spec.contains(chosen, prereleases=True):
                    self._record(
                        f"{source} requires {dep}{spec} but {dep} {chosen} is already selected "
                        f"({_describe(dep, constraints[dep])})"
                    )
                    consistent = False
                    break
            if not consistent:
                continue
            result = self.solve({**pinned, name: version}, new_constraints)
            if result is not None:
                return result
        return None

    def _record(self, message: str) -> None:
        if message not in self.conflicts:
            self.conflicts.append(message)


def resolve(requirements: Mapping[str, str], index: PackageIndex) -> dict[str, Version]:
    """Resolve ``requirements`` against ``index``, preferring highest versions.

    ``requirements`` maps project names to specifier strings (``""`` means
    any version).  ``index`` maps each project to its available versions and,
    for every version, that version's own requirements.  Packages are visited
    in name order and candidates in descending version order, so the result
    is deterministic.  Returns the selected versions keyed by normalised name
    in sorted order.

    Raises :class:`ResolutionConflict` when the graph is unsatisfiable; its
    explanation lists every distinct conflict met while backtracking, in the
    order they were encountered.
    """
    parsed_index = {
        normalize_name(name): {
            Version.parse(version): {
                normalize_name(dep): SpecifierSet.parse(spec) for dep, spec in deps.items()
            }
            for version, deps in versions.items()
        }
        for name, versions in index.items()
    }
    constraints = {
        normalize_name(name): [("<root>", SpecifierSet.parse(spec))]
        for name, spec in requirements.items()
    }
    resolver = _Resolver(parsed_index)
    result = resolver.solve({}, constraints)
    if result is None:
        details = "\n".join(f"- {conflict}" for conflict in resolver.conflicts)
        raise ResolutionConflict(f"unable to resolve requirements:\n{details}")
    return dict(sorted(result.items()))
