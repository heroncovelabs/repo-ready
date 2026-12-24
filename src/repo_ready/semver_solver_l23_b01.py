"""Deterministic PEP 440 version parsing, constraint evaluation and resolution.

Standard library only.  Three layers are provided:

* :func:`parse_version` turns a PEP 440 version string (epoch, release,
  pre-, post-, dev-release and local segments, with the spec's alternative
  spellings normalised) into a totally ordered :class:`Version`.
* :func:`parse_specifier_set` parses comma separated clauses using ``==``,
  ``!=``, ``>=``, ``<=``, ``>``, ``<``, ``~=`` and ``===`` (``==``/``!=``
  also accept ``.*`` prefix wildcards) into a :class:`SpecifierSet`.
* :func:`resolve` performs a depth-first backtracking search over a package
  index, always trying the highest compatible version first, and raises
  :class:`ResolutionError` with a human readable explanation of the conflict
  when the requirements cannot be satisfied.

The index is a plain mapping ``{package: {version: {dependency: specifier}}}``
so callers can feed it from any source.  Package names are normalised per
PEP 503 everywhere and the search order is fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import total_ordering

__all__ = [
    "Conflict",
    "InvalidSpecifier",
    "InvalidVersion",
    "Resolution",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "normalize_name",
    "parse_specifier_set",
    "parse_version",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|a|b|c|rc)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?:(?:-(?P<post_n1>[0-9]+))|(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?))?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_ALIASES = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
_CLAUSE_RE = re.compile(r"^\s*(?P<op>~=|===|==|!=|<=|>=|<|>)\s*(?P<version>[^\s,]+)\s*$")
_NAME_SEP_RE = re.compile(r"[-_.]+")


class InvalidVersion(ValueError):
    """Raised for strings that are not valid PEP 440 versions."""


class InvalidSpecifier(ValueError):
    """Raised for malformed version constraints."""


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a project name."""
    return _NAME_SEP_RE.sub("-", name.strip()).lower()


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version; compare instances with the usual operators."""

    epoch: int = 0
    release: tuple[int, ...] = (0,)
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] | None = None

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def is_postrelease(self) -> bool:
        return self.post is not None

    @property
    def public(self) -> Version:
        """This version without its local segment."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev, None)

    @property
    def base(self) -> Version:
        """Epoch and release only (``1.2rc1.post3`` -> ``1.2``)."""
        return Version(self.epoch, self.release)

    def _key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.post is None and self.dev is not None:
            pre: tuple = (-2, "", 0)  # 1.0.dev0 sorts before 1.0a0
        elif self.pre is None:
            pre = (1, "", 0)
        else:
            pre = (0, self.pre[0], self.pre[1])
        post = (-1, 0) if self.post is None else (0, self.post)
        dev = (1, 0) if self.dev is None else (0, self.dev)
        if self.local is None:
            local: tuple = ()
        else:
            # Numeric segments sort above alphanumeric ones.
            local = tuple((1, p, "") if isinstance(p, int) else (0, 0, p) for p in self.local)
        return (self.epoch, tuple(release), pre, post, dev, (self.local is not None, local))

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
        parts = []
        if self.epoch:
            parts.append(f"{self.epoch}!")
        parts.append(".".join(str(p) for p in self.release))
        if self.pre is not None:
            parts.append(f"{self.pre[0]}{self.pre[1]}")
        if self.post is not None:
            parts.append(f".post{self.post}")
        if self.dev is not None:
            parts.append(f".dev{self.dev}")
        if self.local is not None:
            parts.append("+" + ".".join(str(p) for p in self.local))
        return "".join(parts)

    def __repr__(self) -> str:
        return f"Version({str(self)!r})"


def parse_version(text: str | Version) -> Version:
    """Parse ``text`` into a :class:`Version` (raises :class:`InvalidVersion`)."""
    if isinstance(text, Version):
        return text
    match = _VERSION_RE.match(text) if isinstance(text, str) else None
    if match is None:
        raise InvalidVersion(f"invalid version: {text!r}")
    pre = None
    if match["pre_l"]:
        label = match["pre_l"].lower()
        pre = (_PRE_ALIASES.get(label, label), int(match["pre_n"] or 0))
    post = None
    if match["post_n1"] is not None:
        post = int(match["post_n1"])
    elif match["post_l"]:
        post = int(match["post_n2"] or 0)
    dev = int(match["dev_n"] or 0) if match["dev_l"] else None
    local = None
    if match["local"]:
        local = tuple(
            int(p) if p.isdigit() else p.lower() for p in re.split(r"[-_.]", match["local"])
        )
    return Version(
        epoch=int(match["epoch"] or 0),
        release=tuple(int(p) for p in match["release"].split(".")),
        pre=pre,
        post=post,
        dev=dev,
        local=local,
    )


def _padded(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return tuple(release) + (0,) * max(0, length - len(release))


@dataclass(frozen=True)
class Specifier:
    """A single version clause such as ``>=1.2`` or ``==2.*``."""

    operator: str
    version: str

    def __post_init__(self) -> None:
        if self.operator not in {"~=", "===", "==", "!=", "<=", ">=", "<", ">"}:
            raise InvalidSpecifier(f"unknown operator: {self.operator!r}")
        if self.operator == "===":
            return
        text = self.version
        if text.endswith(".*"):
            if self.operator not in {"==", "!="}:
                raise InvalidSpecifier(f"wildcard not allowed with {self.operator}: {self}")
            text = text[:-2]
        try:
            parsed = parse_version(text)
        except InvalidVersion as exc:
            raise InvalidSpecifier(f"invalid version in specifier {self}") from exc
        if self.operator == "~=" and len(parsed.release) < 2:
            raise InvalidSpecifier(f"~= requires at least two release segments: {self}")
        if self.operator not in {"==", "!="} and parsed.local is not None:
            raise InvalidSpecifier(f"local versions only allowed with == or !=: {self}")

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"

    @property
    def is_wildcard(self) -> bool:
        return self.version.endswith(".*")

    @property
    def target(self) -> Version:
        return parse_version(self.version[:-2] if self.is_wildcard else self.version)

    @property
    def mentions_prerelease(self) -> bool:
        if self.operator == "===":
            return False
        return self.target.is_prerelease

    def contains(self, version: str | Version) -> bool:
        """Return whether ``version`` satisfies this clause (pre-releases included)."""
        if self.operator == "===":
            return str(version).strip().lower() == self.version.strip().lower()
        candidate = parse_version(version)
        target = self.target
        op = self.operator
        if op in {"==", "!="}:
            result = self._equal(candidate, target)
            return result if op == "==" else not result
        public = candidate.public
        if op == ">=":
            return public >= target
        if op == "<=":
            return public <= target
        if op == "~=":
            prefix = target.release[:-1]
            return (
                public >= target
                and candidate.epoch == target.epoch
                and _padded(candidate.release, len(prefix))[: len(prefix)] == prefix
            )
        if op == "<":
            if not public < target:
                return False
            # <V excludes pre-releases of V unless V itself is a pre-release.
            if not target.is_prerelease and candidate.is_prerelease:
                return candidate.base < target.base
            return True
        # op == ">"
        if not public > target:
            return False
        # >V excludes post-releases of V unless V itself is a post-release.
        if not target.is_postrelease and candidate.is_postrelease:
            return candidate.base != target.base
        return True

    def _equal(self, candidate: Version, target: Version) -> bool:
        if self.is_wildcard:
            if candidate.epoch != target.epoch:
                return False
            n = len(target.release)
            if _padded(candidate.release, n)[:n] != target.release:
                return False
            return True
        if target.local is None:
            return candidate.public == target
        return candidate == target


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of :class:`Specifier` clauses (empty set matches anything)."""

    specifiers: tuple[Specifier, ...] = ()

    def __str__(self) -> str:
        return ",".join(str(s) for s in self.specifiers)

    def __and__(self, other: SpecifierSet) -> SpecifierSet:
        return SpecifierSet(self.specifiers + other.specifiers)

    def __bool__(self) -> bool:
        return bool(self.specifiers)

    def contains(self, version: str | Version, prereleases: bool | None = None) -> bool:
        """Return whether ``version`` satisfies every clause.

        Pre-releases are rejected unless ``prereleases`` is true or (when it is
        ``None``) a clause explicitly names a pre-release.
        """
        try:
            candidate = parse_version(version)
        except InvalidVersion:
            # Only arbitrary equality can match a non-PEP 440 version string.
            return bool(self.specifiers) and all(
                s.operator == "===" and s.contains(str(version)) for s in self.specifiers
            )
        if prereleases is None:
            prereleases = any(s.mentions_prerelease for s in self.specifiers)
        if candidate.is_prerelease and not prereleases:
            return False
        return all(s.contains(candidate) for s in self.specifiers)

    def __contains__(self, version: str | Version) -> bool:
        return self.contains(version)

    def filter(
        self, versions: Iterable[str | Version], prereleases: bool | None = None
    ) -> list[Version]:
        """Return matching versions sorted from highest to lowest."""
        return sorted(
            {parse_version(v) for v in versions if self.contains(v, prereleases)},
            reverse=True,
        )


def parse_specifier_set(text: str | SpecifierSet | None) -> SpecifierSet:
    """Parse a comma separated constraint string such as ``">=1.0,<2,!=1.3"``."""
    if isinstance(text, SpecifierSet):
        return text
    if text is None or not text.strip() or text.strip() == "*":
        return SpecifierSet()
    clauses = []
    for raw in text.split(","):
        match = _CLAUSE_RE.match(raw)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier clause: {raw.strip()!r} in {text!r}")
        clauses.append(Specifier(match["op"], match["version"]))
    return SpecifierSet(tuple(clauses))


# --------------------------------------------------------------------------- resolver

ROOT = "<root>"


@dataclass(frozen=True)
class Conflict:
    """Why no version of ``package`` could be selected."""

    package: str
    constraints: tuple[tuple[str, str], ...]  # (required_by, specifier)
    available: tuple[str, ...]
    pinned: str | None = None

    def explain(self) -> str:
        reqs = "; ".join(
            f"{by} requires {self.package}{spec or ' (any version)'}"
            for by, spec in self.constraints
        )
        if not self.available:
            return f"{self.package}: no versions available ({reqs})"
        if self.pinned is not None:
            return f"{self.package}: already selected {self.pinned} but {reqs}"
        return (
            f"{self.package}: no version satisfies all constraints ({reqs}); "
            f"available: {', '.join(self.available)}"
        )


class ResolutionError(Exception):
    """Raised when the requirements cannot be satisfied."""

    def __init__(self, conflict: Conflict, message: str | None = None) -> None:
        self.conflict = conflict
        super().__init__(message or f"unsatisfiable requirements: {conflict.explain()}")


@dataclass(frozen=True)
class Resolution:
    """The selected version of every package reached from the requirements."""

    pins: Mapping[str, Version]
    required_by: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, str]:
        return {name: str(self.pins[name]) for name in sorted(self.pins)}

    def __getitem__(self, name: str) -> Version:
        return self.pins[normalize_name(name)]

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and normalize_name(name) in self.pins

    def __len__(self) -> int:
        return len(self.pins)


_Index = dict[str, dict[Version, tuple[str, dict[str, SpecifierSet]]]]


def _normalise_index(index: Mapping[str, Mapping[str, Mapping[str, str] | None]]) -> _Index:
    result: _Index = {}
    for name, versions in index.items():
        bucket = result.setdefault(normalize_name(name), {})
        for raw_version, deps in versions.items():
            parsed = parse_version(raw_version)
            bucket[parsed] = (
                str(raw_version),
                {
                    normalize_name(dep): parse_specifier_set(spec)
                    for dep, spec in sorted((deps or {}).items())
                },
            )
    return result


class _Search:
    def __init__(self, index: _Index, prereleases: bool, max_steps: int) -> None:
        self.index = index
        self.prereleases = prereleases
        self.max_steps = max_steps
        self.steps = 0
        self.last_conflict: Conflict | None = None
        self.best_depth = -1

    def _record(self, conflict: Conflict, depth: int) -> None:
        if depth >= self.best_depth:
            self.best_depth = depth
            self.last_conflict = conflict

    def _candidates(self, name: str, constraints: list[tuple[str, SpecifierSet]]) -> list[Version]:
        combined = SpecifierSet()
        for _, spec in constraints:
            combined = combined & spec
        allow_pre = self.prereleases or None
        return combined.filter(self.index.get(name, {}).keys(), allow_pre)

    def _conflict(
        self, name: str, constraints: list[tuple[str, SpecifierSet]], pinned: Version | None = None
    ) -> Conflict:
        available = tuple(
            str(v) for v in sorted(self.index.get(name, {}).keys(), reverse=True)
        )
        return Conflict(
            package=name,
            constraints=tuple(sorted((by, str(spec)) for by, spec in constraints)),
            available=available,
            pinned=None if pinned is None else str(pinned),
        )

    def run(
        self,
        pins: dict[str, Version],
        constraints: dict[str, list[tuple[str, SpecifierSet]]],
        depth: int = 0,
    ) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pins)
        if not pending:
            return pins
        # Most constrained first (fewest candidates), ties broken by name.
        options = []
        for name in pending:
            cands = self._candidates(name, constraints[name])
            if not cands:
                self._record(self._conflict(name, constraints[name]), depth)
                return None
            options.append((len(cands), name, cands))
        _, name, candidates = min(options, key=lambda item: (item[0], item[1]))
        for candidate in candidates:
            self.steps += 1
            if self.steps > self.max_steps:
                raise ResolutionError(
                    self.last_conflict or self._conflict(name, constraints[name]),
                    f"resolution aborted after {self.max_steps} steps",
                )
            label = f"{name}=={self.index[name][candidate][0]}"
            deps = self.index[name][candidate][1]
            ok = True
            for dep, spec in deps.items():
                if dep in pins and not spec.contains(pins[dep], prereleases=True):
                    self._record(
                        self._conflict(dep, constraints.get(dep, []) + [(label, spec)], pins[dep]),
                        depth,
                    )
                    ok = False
                    break
            if not ok:
                continue
            new_pins = dict(pins)
            new_pins[name] = candidate
            new_constraints = {k: list(v) for k, v in constraints.items()}
            for dep, spec in deps.items():
                new_constraints.setdefault(dep, []).append((label, spec))
            result = self.run(new_pins, new_constraints, depth + 1)
            if result is not None:
                return result
        return None


def resolve(
    requirements: Mapping[str, str | None] | Iterable[tuple[str, str | None]],
    index: Mapping[str, Mapping[str, Mapping[str, str] | None]],
    *,
    prereleases: bool = False,
    max_steps: int = 100_000,
) -> Resolution:
    """Select the highest compatible version of every transitively required package.

    ``requirements`` maps root package names to specifier strings; ``index``
    maps each package to ``{version: {dependency: specifier}}``.  The search
    backtracks over earlier choices when a later package has no compatible
    version, and raises :class:`ResolutionError` describing the conflict when
    no assignment exists.
    """
    items = list(requirements.items() if isinstance(requirements, Mapping) else requirements)
    normalised = _normalise_index(index)
    constraints: dict[str, list[tuple[str, SpecifierSet]]] = {}
    for name, spec in items:
        constraints.setdefault(normalize_name(name), []).append((ROOT, parse_specifier_set(spec)))
    search = _Search(normalised, prereleases, max_steps)
    result = search.run({}, constraints)
    if result is None:
        assert search.last_conflict is not None
        raise ResolutionError(search.last_conflict)
    required_by: dict[str, set[str]] = {name: set() for name in result}
    for name, _spec in items:
        required_by[normalize_name(name)].add(ROOT)
    for name, version in result.items():
        for dep in normalised[name][version][1]:
            required_by.setdefault(dep, set()).add(name)
    return Resolution(
        pins={name: result[name] for name in sorted(result)},
        required_by={name: tuple(sorted(by)) for name, by in sorted(required_by.items())},
    )
