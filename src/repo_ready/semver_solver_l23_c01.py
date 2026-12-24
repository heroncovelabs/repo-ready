"""Deterministic PEP 440 version constraint solver.

Provides a stdlib-only subset of PEP 440: version parsing (epoch, release,
pre/post/dev segments and local labels), total ordering, specifier evaluation
for ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=`` (including ``==X.*``
and ``!=X.*`` prefix matching), and a backtracking resolver that picks the
highest compatible version of every package across a transitive dependency
graph.  When no assignment satisfies every constraint, :class:`ResolutionError`
carries a human-readable explanation naming the conflicting requirements.

Resolution is deterministic: packages are processed in a stable order, and
candidate versions are always tried from highest to lowest.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "InvalidSpecifier",
    "InvalidVersion",
    "Requirement",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "canonicalize_name",
    "parse_requirement",
    "resolve",
]


class InvalidVersion(ValueError):
    """Raised when a version string is not PEP 440 compliant."""


class InvalidSpecifier(ValueError):
    """Raised when a specifier string cannot be parsed."""


_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_l>a|b|c|rc|alpha|beta|pre|preview)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?:-(?P<post_n1>[0-9]+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PRE_ALIASES = {"a": "a", "alpha": "a", "b": "b", "beta": "b", "c": "rc", "rc": "rc", "pre": "rc", "preview": "rc"}
_PRE_ORDER = {"a": 0, "b": 1, "rc": 2}

_NAME_NORMALIZE_RE = re.compile(r"[-_.]+")


def canonicalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project name."""
    return _NAME_NORMALIZE_RE.sub("-", name.strip()).lower()


@total_ordering
class Version:
    """A parsed PEP 440 version with total ordering."""

    __slots__ = ("epoch", "release", "pre", "post", "dev", "local", "_key")

    def __init__(self, text: str) -> None:
        if not isinstance(text, str):
            raise InvalidVersion("version must be a string")
        match = _VERSION_RE.match(text)
        if not match:
            raise InvalidVersion(f"invalid version: {text!r}")
        self.epoch = int(match.group("epoch") or 0)
        self.release = tuple(int(part) for part in match.group("release").split("."))
        pre_l = match.group("pre_l")
        self.pre = (_PRE_ALIASES[pre_l.lower()], int(match.group("pre_n") or 0)) if pre_l else None
        if match.group("post_n1") is not None:
            self.post: int | None = int(match.group("post_n1"))
        elif match.group("post_l"):
            self.post = int(match.group("post_n2") or 0)
        else:
            self.post = None
        self.dev = int(match.group("dev_n") or 0) if match.group("dev_l") else None
        local = match.group("local")
        self.local = tuple(re.split(r"[-_.]", local.lower())) if local else None
        self._key = self._compute_key()

    def _compute_key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (-1,)  # X.devN sorts before X.aN
        elif self.pre is None:
            pre_key = (3,)
        else:
            pre_key = (_PRE_ORDER[self.pre[0]], self.pre[1])
        post_key: tuple = (-1,) if self.post is None else (self.post,)
        dev_key: tuple = (float("inf"),) if self.dev is None else (self.dev,)
        if self.local is None:
            local_key: tuple = ()
        else:
            local_key = tuple((1, int(p), "") if p.isdigit() else (0, 0, p) for p in self.local)
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

    @property
    def public(self) -> str:
        return str(self).split("+", 1)[0]

    @property
    def base_version(self) -> str:
        prefix = f"{self.epoch}!" if self.epoch else ""
        return prefix + ".".join(str(p) for p in self.release)

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    def __str__(self) -> str:
        text = self.base_version
        if self.pre is not None:
            text += f"{self.pre[0]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        if self.local is not None:
            text += "+" + ".".join(self.local)
        return text

    def __repr__(self) -> str:
        return f"Version({str(self)!r})"

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key < other._key


def _as_version(value: str | Version) -> Version:
    return value if isinstance(value, Version) else Version(value)


_SPEC_RE = re.compile(r"^\s*(?P<op>~=|===|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,;]+)\s*$")


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``~=2.0.1``."""

    operator: str
    version: str

    @classmethod
    def parse(cls, text: str) -> "Specifier":
        match = _SPEC_RE.match(text)
        if not match:
            raise InvalidSpecifier(f"invalid specifier: {text!r}")
        op, ver = match.group("op"), match.group("version")
        if ver.endswith(".*"):
            if op not in ("==", "!="):
                raise InvalidSpecifier(f"wildcard only allowed with == or !=: {text!r}")
            Version(ver[:-2])
        elif op != "===":
            parsed = Version(ver)
            if op == "~=" and len(parsed.release) < 2:
                raise InvalidSpecifier(f"~= requires at least two release segments: {text!r}")
        return cls(op, ver)

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"

    def contains(self, candidate: str | Version, prereleases: bool = False) -> bool:
        if self.operator == "===":
            return str(candidate).strip().lower() == self.version.lower()
        cand = _as_version(candidate)
        if cand.is_prerelease and not prereleases and not self._mentions_prerelease():
            return False
        op = self.operator
        if self.version.endswith(".*"):
            matched = _prefix_match(cand, Version(self.version[:-2]))
            return matched if op == "==" else not matched
        spec = Version(self.version)
        if op == "==":
            return _equal(cand, spec)
        if op == "!=":
            return not _equal(cand, spec)
        public = Version(cand.public)
        if op == ">=":
            return public >= spec
        if op == "<=":
            return public <= spec
        if op == ">":
            if public <= spec:
                return False
            # >V excludes post-releases of V unless V itself is a post-release.
            return not (spec.post is None and cand.post is not None and cand.base_version == spec.base_version
                        and cand.pre is None and spec.pre is None)
        if op == "<":
            if public >= spec:
                return False
            # <V excludes pre-releases of V unless V itself is a pre-release.
            return not (not spec.is_prerelease and cand.is_prerelease
                        and Version(cand.base_version) == Version(spec.base_version))
        if op == "~=":
            prefix = Version(".".join(str(p) for p in spec.release[:-1]))
            if spec.epoch:
                prefix = Version(f"{spec.epoch}!{prefix}")
            return public >= spec and _prefix_match(cand, prefix)
        raise InvalidSpecifier(f"unsupported operator: {op}")  # pragma: no cover

    def _mentions_prerelease(self) -> bool:
        text = self.version[:-2] if self.version.endswith(".*") else self.version
        try:
            return Version(text).is_prerelease
        except InvalidVersion:
            return False


def _equal(cand: Version, spec: Version) -> bool:
    if spec.local is None:
        return Version(cand.public) == spec
    return cand == spec


def _prefix_match(cand: Version, prefix: Version) -> bool:
    if cand.epoch != prefix.epoch:
        return False
    size = len(prefix.release)
    padded = tuple(cand.release) + (0,) * max(0, size - len(cand.release))
    if padded[:size] != prefix.release:
        return False
    if prefix.pre is not None or prefix.post is not None or prefix.dev is not None:
        return Version(cand.public) >= prefix
    return True


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of :class:`Specifier` clauses; empty matches everything."""

    specifiers: tuple[Specifier, ...] = ()

    @classmethod
    def parse(cls, text: str | None) -> "SpecifierSet":
        if text is None or not text.strip():
            return cls(())
        parts = [p for p in (s.strip() for s in text.split(",")) if p]
        return cls(tuple(Specifier.parse(p) for p in parts))

    def __str__(self) -> str:
        return ",".join(str(s) for s in sorted(self.specifiers, key=lambda s: (s.operator, s.version)))

    def contains(self, candidate: str | Version, prereleases: bool = False) -> bool:
        cand = _as_version(candidate)
        if not self.specifiers:
            return prereleases or not cand.is_prerelease
        return all(spec.contains(cand, prereleases) for spec in self.specifiers)

    def __and__(self, other: "SpecifierSet") -> "SpecifierSet":
        return SpecifierSet(self.specifiers + other.specifiers)


_REQ_RE = re.compile(r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*(?P<spec>.*?)\s*$")


@dataclass(frozen=True)
class Requirement:
    """A project name plus a :class:`SpecifierSet`."""

    name: str
    specifier: SpecifierSet = field(default_factory=SpecifierSet)

    def __str__(self) -> str:
        return f"{self.name}{self.specifier}"


def parse_requirement(text: str | Requirement) -> Requirement:
    """Parse ``"name>=1,<2"`` (markers after ``;`` are ignored)."""
    if isinstance(text, Requirement):
        return text
    body = text.split(";", 1)[0]
    match = _REQ_RE.match(body)
    if not match:
        raise InvalidSpecifier(f"invalid requirement: {text!r}")
    spec = match.group("spec").strip()
    if spec.startswith("(") and spec.endswith(")"):
        spec = spec[1:-1]
    return Requirement(canonicalize_name(match.group("name")), SpecifierSet.parse(spec))


class ResolutionError(Exception):
    """Raised when no assignment satisfies every constraint."""

    def __init__(self, package: str, constraints: list[tuple[str, str]], available: list[str]) -> None:
        self.package = package
        self.constraints = constraints
        self.available = available
        lines = [f"cannot resolve {package!r}: no version satisfies all constraints"]
        for origin, spec in constraints:
            lines.append(f"  - {origin} requires {package}{spec or ' (any)'}")
        lines.append("  available versions: " + (", ".join(available) if available else "(none)"))
        super().__init__("\n".join(lines))


Index = Mapping[str, Mapping[str, Iterable[str | Requirement]]]


def resolve(
    requirements: Iterable[str | Requirement],
    index: Index,
    *,
    prereleases: bool = False,
    max_steps: int = 100_000,
) -> dict[str, str]:
    """Resolve ``requirements`` against ``index`` with backtracking.

    ``index`` maps project name to ``{version: [dependency requirement, ...]}``.
    Returns ``{canonical_name: version}`` sorted by name.  Highest compatible
    versions are preferred; on dead ends the solver backtracks to earlier
    choices.  Raises :class:`ResolutionError` explaining the conflict that
    blocked resolution.
    """
    catalog: dict[str, dict[Version, tuple[Requirement, ...]]] = {}
    raw_versions: dict[tuple[str, Version], str] = {}
    for name, versions in index.items():
        cname = canonicalize_name(name)
        bucket = catalog.setdefault(cname, {})
        for ver_text, deps in versions.items():
            ver = Version(ver_text)
            bucket[ver] = tuple(parse_requirement(d) for d in deps)
            raw_versions[(cname, ver)] = ver_text

    roots = [parse_requirement(r) for r in requirements]
    root_constraints: list[tuple[str, Requirement]] = [("<root>", r) for r in roots]
    steps = 0
    best_failure: list[ResolutionError] = []

    def explain(pkg: str, constraints: list[tuple[str, Requirement]]) -> ResolutionError:
        relevant = sorted({(origin, str(req.specifier)) for origin, req in constraints if req.name == pkg})
        available = [str(v) for v in sorted(catalog.get(pkg, {}), reverse=True)]
        return ResolutionError(pkg, relevant, available)

    def solve(chosen: dict[str, Version], constraints: list[tuple[str, Requirement]]) -> dict[str, Version] | None:
        nonlocal steps
        steps += 1
        if steps > max_steps:
            raise ResolutionError("<solver>", [("<solver>", f"step limit {max_steps} exceeded")], [])
        # Validate already chosen pins against all constraints.
        for origin, req in constraints:
            if req.name in chosen and not req.specifier.contains(chosen[req.name], True):
                best_failure.append(explain(req.name, constraints))
                return None
        pending = sorted({req.name for _, req in constraints if req.name not in chosen})
        if not pending:
            return chosen
        pkg = pending[0]
        spec = SpecifierSet()
        for _, req in constraints:
            if req.name == pkg:
                spec = spec & req.specifier
        candidates = [v for v in sorted(catalog.get(pkg, {}), reverse=True) if spec.contains(v, prereleases)]
        if not candidates:
            best_failure.append(explain(pkg, constraints))
            return None
        for ver in candidates:
            origin = f"{pkg}=={raw_versions[(pkg, ver)]}"
            extra = [(origin, dep) for dep in catalog[pkg][ver]]
            result = solve({**chosen, pkg: ver}, constraints + extra)
            if result is not None:
                return result
        return None

    solution = solve({}, root_constraints)
    if solution is None:
        # Report the first conflict found: deterministic and closest to the roots.
        raise best_failure[0]
    return {name: raw_versions[(name, solution[name])] for name in sorted(solution)}
