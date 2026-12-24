"""Deterministic PEP 440 version parsing, specifier evaluation and resolution.

The module uses only the standard library.  It provides:

* :func:`parse_version` / :class:`Version` - PEP 440 version parsing and
  total ordering (epoch, release, pre-, post- and dev-releases, local labels
  are kept but ignored for ordering).
* :class:`Specifier` / :class:`SpecifierSet` - the clauses ``==``, ``!=``,
  ``>=``, ``<=``, ``>``, ``<``, ``~=``, ``===`` and the ``==X.*`` / ``!=X.*``
  prefix forms, combined with commas.
* :func:`resolve` - a backtracking resolver over a package index that picks
  the highest compatible version of each package and explains conflicts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "Resolution",
    "ResolutionError",
    "Specifier",
    "SpecifierSet",
    "Version",
    "VersionError",
    "parse_version",
    "resolve",
]


class VersionError(ValueError):
    """Raised for malformed version or specifier text."""


class ResolutionError(Exception):
    """Raised when no assignment satisfies the requirements.

    ``explanation`` is a human-readable, deterministic description of the
    conflict that was reached last during backtracking.
    """

    def __init__(self, explanation: str) -> None:
        super().__init__(explanation)
        self.explanation = explanation


_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_tag>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_num>\d+)?)?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?P<post_tag>post|rev|r)[-_.]?(?P<post_num>\d+)?)?
    (?:[-_.]?(?P<dev_tag>dev)[-_.]?(?P<dev_num>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}


@dataclass(frozen=True, order=False)
class Version:
    """A parsed PEP 440 version.  Ordering ignores the local label."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[int, int] | None  # (rank, number); rank 0=a, 1=b, 2=rc
    post: int | None
    dev: int | None
    local: str | None = None

    def _key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is not None:
            pre_key: tuple[int, ...] = (1, self.pre[0], self.pre[1])
        elif self.post is None and self.dev is not None:
            pre_key = (0,)  # 1.0.dev1 sorts before any 1.0a1
        else:
            pre_key = (2,)  # final release sorts after all pre-releases
        post_key = (0,) if self.post is None else (1, self.post)
        dev_key = (1,) if self.dev is None else (0, self.dev)
        return (self.epoch, tuple(release), pre_key, post_key, dev_key)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() >= other._key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        parts = []
        if self.epoch:
            parts.append(f"{self.epoch}!")
        parts.append(".".join(str(n) for n in self.release))
        if self.pre is not None:
            parts.append(["a", "b", "rc"][self.pre[0]] + str(self.pre[1]))
        if self.post is not None:
            parts.append(f".post{self.post}")
        if self.dev is not None:
            parts.append(f".dev{self.dev}")
        if self.local:
            parts.append(f"+{self.local}")
        return "".join(parts)


def parse_version(text: str) -> Version:
    """Parse a PEP 440 version string.

    Raises :class:`VersionError` for empty, non-string or malformed input.
    """
    if not isinstance(text, str):
        raise VersionError(f"version must be a string, got {type(text).__name__}")
    if not text.strip():
        raise VersionError("version must not be empty")
    match = _VERSION_RE.match(text)
    if match is None:
        raise VersionError(f"invalid PEP 440 version: {text!r}")
    release = tuple(int(part) for part in match.group("release").split("."))
    pre = None
    if match.group("pre_tag"):
        tag = match.group("pre_tag").lower()
        pre = (_PRE_RANK[tag], int(match.group("pre_num") or 0))
    post = None
    if match.group("post_implicit") is not None:
        post = int(match.group("post_implicit"))
    elif match.group("post_tag"):
        post = int(match.group("post_num") or 0)
    dev = None
    if match.group("dev_tag"):
        dev = int(match.group("dev_num") or 0)
    return Version(
        epoch=int(match.group("epoch") or 0),
        release=release,
        pre=pre,
        post=post,
        dev=dev,
        local=match.group("local"),
    )


_SPEC_RE = re.compile(r"^\s*(?P<op>~=|===|==|!=|<=|>=|<|>)\s*(?P<version>[^\s]+?)\s*$")
_OPS = ("~=", "===", "==", "!=", "<=", ">=", "<", ">")


@dataclass(frozen=True)
class Specifier:
    """A single clause such as ``>=1.2`` or ``==1.*``."""

    op: str
    spec: str
    version: Version | None  # None for arbitrary equality (===)
    wildcard: bool = False

    def contains(self, candidate: Version | str) -> bool:
        """Return whether ``candidate`` satisfies this clause."""
        if isinstance(candidate, str):
            candidate = parse_version(candidate)
        if self.op == "===":
            return str(candidate).lower() == self.spec.lower()
        assert self.version is not None
        if self.wildcard:
            matched = _prefix_matches(candidate, self.version)
            return matched if self.op == "==" else not matched
        if self.op == "==":
            return candidate == self.version
        if self.op == "!=":
            return candidate != self.version
        if self.op == ">=":
            return candidate >= self.version
        if self.op == "<=":
            return candidate <= self.version
        if self.op == ">":
            return candidate > self.version and not _is_local_of(candidate, self.version)
        if self.op == "<":
            return candidate < self.version and not _is_pre_of_final(candidate, self.version)
        if self.op == "~=":
            return candidate >= self.version and _prefix_matches(
                candidate, _compatible_prefix(self.version)
            )
        raise VersionError(f"unknown operator: {self.op!r}")


def _same_base(candidate: Version, bound: Version) -> bool:
    """Whether both versions share epoch and release, ignoring trailing zeros."""
    if candidate.epoch != bound.epoch:
        return False
    return _trim(candidate.release) == _trim(bound.release)


def _trim(release: tuple[int, ...]) -> tuple[int, ...]:
    trimmed = list(release)
    while len(trimmed) > 1 and trimmed[-1] == 0:
        trimmed.pop()
    return tuple(trimmed)


def _is_local_of(candidate: Version, bound: Version) -> bool:
    """``>V`` excludes post-releases of ``V`` itself."""
    return _same_base(candidate, bound) and candidate.post is not None and bound.post is None and candidate.pre is None


def _is_pre_of_final(candidate: Version, bound: Version) -> bool:
    """``<V`` excludes pre-releases of ``V`` itself."""
    return _same_base(candidate, bound) and candidate.pre is not None and bound.pre is None


def _prefix_matches(candidate: Version, prefix: Version) -> bool:
    if candidate.epoch != prefix.epoch:
        return False
    width = len(prefix.release)
    padded = candidate.release + (0,) * max(0, width - len(candidate.release))
    return padded[:width] == prefix.release


def _compatible_prefix(version: Version) -> Version:
    if len(version.release) < 2:
        raise VersionError("~= requires at least two release segments")
    return Version(version.epoch, version.release[:-1], None, None, None)


def _parse_clause(text: str) -> Specifier:
    match = _SPEC_RE.fullmatch(text)
    if match is None:
        raise VersionError(f"invalid specifier clause: {text!r}")
    op = match.group("op")
    spec = match.group("version")
    if op == "===":
        return Specifier(op, spec, None)
    wildcard = spec.endswith(".*")
    if wildcard:
        if op not in ("==", "!="):
            raise VersionError(f"wildcard only allowed with == or !=: {text!r}")
        base = parse_version(spec[:-2])
        if base.pre or base.post is not None or base.dev is not None or base.local:
            raise VersionError(f"wildcard requires a plain release: {text!r}")
        return Specifier(op, spec, base, wildcard=True)
    version = parse_version(spec)
    if op == "~=":
        _compatible_prefix(version)
    return Specifier(op, spec, version)


@dataclass(frozen=True)
class SpecifierSet:
    """Comma-separated clauses that must all hold."""

    clauses: tuple[Specifier, ...] = field(default=())

    @classmethod
    def parse(cls, text: str) -> SpecifierSet:
        """Parse ``text`` such as ``">=1.0,<2"``.  Empty text is rejected."""
        if not isinstance(text, str):
            raise VersionError(f"specifier must be a string, got {type(text).__name__}")
        if not text.strip():
            raise VersionError("specifier must not be empty")
        parts = [part for part in text.split(",")]
        clauses = []
        for part in parts:
            if not part.strip():
                raise VersionError(f"empty clause in specifier: {text!r}")
            clauses.append(_parse_clause(part))
        return cls(tuple(clauses))

    def contains(self, candidate: Version | str) -> bool:
        """Return whether ``candidate`` satisfies every clause."""
        if isinstance(candidate, str):
            candidate = parse_version(candidate)
        return all(clause.contains(candidate) for clause in self.clauses)

    def __str__(self) -> str:
        return ",".join(f"{c.op}{c.spec}" for c in self.clauses)



@dataclass(frozen=True)
class Resolution:
    """A complete assignment of one version per resolved package."""

    pins: Mapping[str, Version]

    def __post_init__(self) -> None:
        object.__setattr__(self, "pins", dict(sorted(self.pins.items())))


Requirement = tuple[str, str]  # (specifier text, requester name)
Index = Mapping[str, Mapping[str, Mapping[str, str]]]


def resolve(index: Index, requirements: Mapping[str, str]) -> Resolution:
    """Resolve ``requirements`` against ``index`` with backtracking.

    ``index`` maps a package name to ``{version text: {dependency: specifier}}``.
    Packages are visited in sorted-name order and each takes the highest
    version that satisfies all constraints accumulated so far.  When a package
    has no admissible version, the search backtracks to an earlier choice and
    tries its next candidate.  Raises :class:`ResolutionError` with an
    explanation of the last conflict when no assignment exists.
    """
    if not isinstance(index, Mapping) or not isinstance(requirements, Mapping):
        raise TypeError("index and requirements must be mappings")
    catalog = _build_catalog(index)
    roots: dict[str, list[Requirement]] = {}
    for name, spec in requirements.items():
        roots.setdefault(_check_name(name), []).append((_check_spec(spec), "<root>"))
    last_conflict: list[str] = []
    result = _search(catalog, roots, {}, last_conflict)
    if result is None:
        reason = last_conflict[-1] if last_conflict else "no compatible versions"
        raise ResolutionError(f"unsatisfiable requirements: {reason}")
    return Resolution(result)


def _check_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("package name must be a non-empty string")
    return name.strip()


def _check_spec(spec: object) -> str:
    if not isinstance(spec, str):
        raise ValueError("specifier must be a string")
    SpecifierSet.parse(spec)  # validates; raises VersionError on bad input
    return spec.strip()


def _build_catalog(index: Index) -> dict[str, dict[Version, dict[str, str]]]:
    catalog: dict[str, dict[Version, dict[str, str]]] = {}
    for name, versions in index.items():
        key = _check_name(name)
        entries: dict[Version, dict[str, str]] = {}
        for text, deps in versions.items():
            version = parse_version(text)
            entries[version] = {
                _check_name(dep): _check_spec(spec) for dep, spec in deps.items()
            }
        catalog[key] = entries
    return catalog


def _search(
    catalog: dict[str, dict[Version, dict[str, str]]],
    pending: dict[str, list[Requirement]],
    chosen: dict[str, Version],
    last_conflict: list[str],
) -> dict[str, Version] | None:
    open_names = sorted(name for name in pending if name not in chosen)
    if not open_names:
        return dict(chosen)
    name = open_names[0]
    constraints = pending[name]
    spec_set = [SpecifierSet.parse(spec) for spec, _ in constraints]
    candidates = sorted(catalog.get(name, {}), reverse=True)
    admissible = [v for v in candidates if all(s.contains(v) for s in spec_set)]
    if not admissible:
        last_conflict.append(_explain(name, constraints, catalog.get(name)))
        return None
    for version in admissible:
        deps = catalog[name][version]
        next_pending = {key: list(value) for key, value in pending.items()}
        ok = True
        for dep, spec in deps.items():
            next_pending.setdefault(dep, []).append((spec, f"{name}=={version}"))
            if dep in chosen and not SpecifierSet.parse(spec).contains(chosen[dep]):
                last_conflict.append(
                    f"{name}=={version} requires {dep}{spec}, but {dep}=={chosen[dep]} is already selected"
                )
                ok = False
                break
        if not ok:
            continue
        result = _search(catalog, next_pending, {**chosen, name: version}, last_conflict)
        if result is not None:
            return result
    return None


def _explain(
    name: str,
    constraints: Sequence[Requirement],
    versions: Mapping[Version, object] | None,
) -> str:
    listed = ", ".join(f"{spec} (from {who})" for spec, who in constraints)
    if not versions:
        return f"{name} has no published versions; constraints: {listed}"
    available = ", ".join(str(v) for v in sorted(versions, reverse=True))
    return f"no version of {name} satisfies {listed}; available: {available}"
