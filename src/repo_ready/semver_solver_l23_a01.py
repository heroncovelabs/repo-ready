"""Deterministic PEP 440 version parsing, constraint evaluation and backtracking resolution.

Pure standard library. The public surface is:

- ``parse_version`` / ``Version``: PEP 440 versions with optional epoch, pre-,
  post- and dev-release segments. Comparison follows PEP 440 ordering, and
  trailing zeros in the release are insignificant (``1.0 == 1.0.0``).
- ``Specifier`` / ``SpecifierSet``: the operators ``==``, ``!=``, ``>=``,
  ``<=``, ``>``, ``<`` and ``~=``. Comma-separated sets are conjunctions.
  Pre- and dev-releases are only matched when a specifier in the set names a
  pre-release version, as PEP 440 prescribes.
- ``resolve``: depth-first backtracking over a package index. Each package gets
  the highest version that satisfies every constraint collected so far, and
  deterministic order is by package name. When no assignment exists,
  ``UnsatisfiableError`` explains which requirements clash.
- ``canonicalize_name``: PEP 503 name normalisation (lowercase, runs of
  ``-_.`` become ``-``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

__all__ = [
    "InvalidSpecifierError",
    "InvalidVersionError",
    "Resolution",
    "Specifier",
    "SpecifierSet",
    "UnsatisfiableError",
    "Version",
    "canonicalize_name",
    "parse_version",
    "resolve",
]


class InvalidVersionError(ValueError):
    """Raised when a version string is not a valid PEP 440 version."""


class InvalidSpecifierError(ValueError):
    """Raised when a specifier or specifier set string is malformed."""


class UnsatisfiableError(ValueError):
    """Raised when no assignment satisfies every requirement.

    ``package`` names the package that could not be placed and ``explanation``
    is a human-readable account of the clashing requirements.
    """

    def __init__(self, package: str, explanation: str) -> None:
        super().__init__(explanation)
        self.package = package
        self.explanation = explanation


_VERSION_RE = re.compile(
    r"^v?(?:(?P<epoch>\d+)!)?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre_l>alpha|a|beta|b|preview|pre|rc|c)[-_.]?(?P<pre_n>\d+)?)?"
    r"(?:-(?P<post_implicit>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n>\d+)?)?"
    r"(?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?$",
    re.IGNORECASE,
)
_PRE_LETTERS = {
    "a": "a", "alpha": "a",
    "b": "b", "beta": "b",
    "c": "rc", "rc": "rc", "pre": "rc", "preview": "rc",
}
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_PRE_NAMES = ("a", "b", "rc")
_SPEC_RE = re.compile(r"^\s*(===|==|!=|~=|>=|<=|>|<)\s*(\S+)\s*$")
_NAME_SEP_RE = re.compile(r"[-_.]+")


def canonicalize_name(name: str) -> str:
    """Return the PEP 503 normalised form of a distribution name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("package name must be a non-empty string")
    return _NAME_SEP_RE.sub("-", name.strip()).lower()


@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version. Use ``parse_version`` to build one."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[int, int] | None
    post: int | None
    dev: int | None

    @property
    def is_prerelease(self) -> bool:
        """True for alpha, beta, release-candidate and dev releases."""
        return self.pre is not None or self.dev is not None

    def _base(self) -> tuple[int, tuple[int, ...]]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        return self.epoch, tuple(release)

    def _key(self) -> tuple:
        if self.pre is not None:
            pre_key = (0, self.pre[0], self.pre[1])
        elif self.post is None and self.dev is not None:
            pre_key = (-1, 0, 0)  # a dev-only release sorts before its pre-releases
        else:
            pre_key = (1, 0, 0)
        post_key = (0, 0) if self.post is None else (1, self.post)
        dev_key = (1, 0) if self.dev is None else (0, self.dev)
        return (*self._base(), pre_key, post_key, dev_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other: "Version") -> bool:
        return self._key() < other._key()

    def __le__(self, other: "Version") -> bool:
        return self._key() <= other._key()

    def __gt__(self, other: "Version") -> bool:
        return self._key() > other._key()

    def __ge__(self, other: "Version") -> bool:
        return self._key() >= other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        text = ".".join(str(part) for part in self.release)
        if self.epoch:
            text = f"{self.epoch}!{text}"
        if self.pre is not None:
            text += f"{_PRE_NAMES[self.pre[0]]}{self.pre[1]}"
        if self.post is not None:
            text += f".post{self.post}"
        if self.dev is not None:
            text += f".dev{self.dev}"
        return text


def parse_version(text: str) -> Version:
    """Parse a PEP 440 version string such as ``1.2.3``, ``2!1.0rc1`` or ``1.0.post2.dev3``.

    Raises ``InvalidVersionError`` for non-strings, empty strings and anything
    that does not match the PEP 440 grammar (local labels are not supported).
    """
    if not isinstance(text, str):
        raise InvalidVersionError(f"version must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise InvalidVersionError("version must not be empty")
    match = _VERSION_RE.match(stripped)
    if match is None:
        raise InvalidVersionError(f"invalid PEP 440 version: {text!r}")
    pre = None
    if match.group("pre_l"):
        letter = _PRE_LETTERS[match.group("pre_l").lower()]
        pre = (_PRE_RANK[letter], int(match.group("pre_n") or 0))
    post = None
    if match.group("post_implicit") is not None:
        post = int(match.group("post_implicit"))
    elif match.group("post_l"):
        post = int(match.group("post_n") or 0)
    dev = None
    if match.group("dev_l"):
        dev = int(match.group("dev_n") or 0)
    return Version(
        epoch=int(match.group("epoch") or 0),
        release=tuple(int(part) for part in match.group("release").split(".")),
        pre=pre,
        post=post,
        dev=dev,
    )


_SUPPORTED_OPERATORS = ("==", "!=", ">=", "<=", ">", "<", "~=")


@dataclass(frozen=True)
class Specifier:
    """One clause such as ``>=1.2`` or ``~=2.2.1``."""

    operator: str
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in _SUPPORTED_OPERATORS:
            raise InvalidSpecifierError(f"unsupported operator: {self.operator!r}")
        if self.operator == "~=" and len(self.version.release) < 2:
            raise InvalidSpecifierError("~= needs at least two release segments")

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"

    def contains(self, version: Version) -> bool:
        """Return whether ``version`` satisfies this clause (pre-release rules not applied)."""
        spec = self.version
        if self.operator == "==":
            return version == spec
        if self.operator == "!=":
            return version != spec
        if self.operator == ">=":
            return version >= spec
        if self.operator == "<=":
            return version <= spec
        if self.operator == ">":
            if version <= spec:
                return False
            # An exclusive bound never admits a post-release of the same version.
            return not (version._base() == spec._base() and version.post is not None)
        if self.operator == "<":
            if version >= spec:
                return False
            # An exclusive bound never admits a pre-release of the same version.
            return not (version._base() == spec._base() and version.is_prerelease)
        # "~=": compatible release, i.e. >= spec and == spec's prefix with the last segment dropped.
        if version < spec:
            return False
        prefix = spec.release[:-1]
        return version.epoch == spec.epoch and version.release[: len(prefix)] == prefix


@dataclass(frozen=True)
class SpecifierSet:
    """A comma-separated conjunction of ``Specifier`` clauses.

    The empty string is valid and matches every release.
    """

    specifiers: tuple[Specifier, ...]

    @classmethod
    def parse(cls, text: str) -> "SpecifierSet":
        """Parse ``">=1.0,<2.0"``. Raises ``InvalidSpecifierError`` on malformed input."""
        if not isinstance(text, str):
            raise InvalidSpecifierError(f"specifier set must be a string, got {type(text).__name__}")
        if not text.strip():
            return cls(())
        clauses: list[Specifier] = []
        for part in text.split(","):
            match = _SPEC_RE.match(part)
            if match is None:
                raise InvalidSpecifierError(f"invalid specifier: {part.strip()!r}")
            operator, raw_version = match.group(1), match.group(2)
            if operator == "===":
                raise InvalidSpecifierError("arbitrary equality (===) is not supported")
            try:
                version = parse_version(raw_version)
            except InvalidVersionError as exc:
                raise InvalidSpecifierError(str(exc)) from exc
            clauses.append(Specifier(operator, version))
        return cls(tuple(clauses))

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers)

    def contains(self, version: Version | str) -> bool:
        """Return whether ``version`` satisfies every clause.

        Pre- and dev-releases are only accepted when a clause in the set names a
        pre-release version (or the set is empty); final releases always qualify.
        """
        if isinstance(version, str):
            version = parse_version(version)
        if version.is_prerelease and not any(s.version.is_prerelease for s in self.specifiers):
            return False
        return all(spec.contains(version) for spec in self.specifiers)


Failure = tuple[str, str]


def _describe(name: str, clauses: list[tuple[SpecifierSet, str]]) -> str:
    parts = []
    for spec, source in clauses:
        shown = str(spec) if str(spec) else "any version"
        parts.append(f"{shown} (from {source})")
    return f"no version of {name} satisfies " + "; ".join(parts)


def _index_versions(index: Mapping[str, Mapping[str, Mapping[str, str]]]) -> dict:
    """Validate and normalise the package index into canonical-name keyed ``Version`` maps."""
    if not isinstance(index, Mapping):
        raise TypeError("index must be a mapping of package name to versions")
    normalised: dict[str, dict[Version, dict[str, SpecifierSet]]] = {}
    for raw_name, releases in index.items():
        name = canonicalize_name(raw_name)
        if name in normalised:
            raise ValueError(f"duplicate package in index: {name}")
        if not isinstance(releases, Mapping):
            raise TypeError(f"versions of {name} must be a mapping")
        table: dict[Version, dict[str, SpecifierSet]] = {}
        for raw_version, raw_deps in releases.items():
            version = parse_version(raw_version)
            if version in table:
                raise ValueError(f"duplicate version of {name} in index: {raw_version}")
            if not isinstance(raw_deps, Mapping):
                raise TypeError(f"dependencies of {name} {raw_version} must be a mapping")
            deps: dict[str, SpecifierSet] = {}
            for dep_name, dep_spec in raw_deps.items():
                deps[canonicalize_name(dep_name)] = SpecifierSet.parse(dep_spec)
            table[version] = deps
        normalised[name] = table
    return normalised


def resolve(requirements: Mapping[str, str], index: Mapping[str, Mapping[str, Mapping[str, str]]]) -> dict[str, str]:
    """Pick one version per package that satisfies every requirement, transitively.

    ``requirements`` maps package names to specifier sets (``""`` means any).
    ``index`` maps package names to ``{version: {dependency: specifier}}``.

    Packages are decided in sorted name order; each takes its highest version
    compatible with every constraint collected so far. When a choice leads to a
    dead end the search backtracks to the next-highest candidate. The result is
    a dict of canonical name to version string, sorted by name.

    Raises ``UnsatisfiableError`` with a conflict explanation when no assignment
    exists, and ``InvalidVersionError`` / ``InvalidSpecifierError`` for malformed
    input.
    """
    if not isinstance(requirements, Mapping):
        raise TypeError("requirements must be a mapping of package name to specifier")
    table = _index_versions(index)

    constraints: dict[str, list[tuple[SpecifierSet, str]]] = {}
    for raw_name, raw_spec in requirements.items():
        name = canonicalize_name(raw_name)
        constraints.setdefault(name, []).append((SpecifierSet.parse(raw_spec), "the requirements"))

    def search(chosen: dict[str, Version], pending: dict[str, list]) -> tuple[dict | None, Failure | None]:
        unresolved = sorted(name for name in pending if name not in chosen)
        if not unresolved:
            return dict(chosen), None
        name = unresolved[0]
        clauses = pending[name]
        candidates = sorted(table.get(name, {}), reverse=True)
        matching = [v for v in candidates if all(spec.contains(v) for spec, _ in clauses)]
        if not matching:
            if not candidates:
                return None, (name, f"no versions of {name} are available in the index")
            return None, (name, _describe(name, clauses))
        failure: Failure | None = None
        for version in matching:
            deps = table[name][version]
            trial = dict(pending)
            for dep, spec in deps.items():
                trial[dep] = list(trial.get(dep, [])) + [(spec, f"{name} {version}")]
            blocked = None
            for dep, spec in deps.items():
                if dep in chosen and not spec.contains(chosen[dep]):
                    blocked = (
                        dep,
                        f"{name} {version} requires {dep} {spec or 'any version'} but {dep} {chosen[dep]} is selected",
                    )
                    break
            if blocked is not None:
                failure = blocked
                continue
            result, sub_failure = search({**chosen, name: version}, trial)
            if result is not None:
                return result, None
            failure = sub_failure
        return None, failure

    result, failure = search({}, constraints)
    if result is None:
        package, explanation = failure if failure is not None else ("", "no assignment satisfies the requirements")
        raise UnsatisfiableError(package, explanation)
    return {name: str(result[name]) for name in sorted(result)}
