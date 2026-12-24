"""PEP 440 version parsing, constraint evaluation and dependency resolution.

Only the Python standard library is used.  The module provides:

* :func:`parse_version` turning strings such as ``"1!2.0.post1"`` or
  ``"3.1rc2.dev4+local.7"`` into comparable :class:`Version` objects;
* :func:`parse_specifiers` turning ``">=1.2,!=1.3.*,<2"`` into a
  :class:`SpecifierSet` supporting ``==``, ``!=``, ``>=``, ``<=``, ``>``,
  ``<`` and ``~=`` (``==``/``!=`` also accept ``.*`` prefix wildcards);
* :func:`resolve`, a deterministic backtracking resolver that selects the
  highest compatible version of every package in a transitive graph and
  raises :class:`ResolutionConflict` with a readable explanation when the
  constraints cannot be satisfied.

Pre-release handling is deliberately literal: a specifier matches exactly
the versions its comparison admits, so pre-releases are neither filtered out
nor preferred.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import total_ordering
from typing import Iterable, Mapping

_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_label>a|alpha|b|beta|c|rc|pre|preview)[-_.]?(?P<pre_num>\d+)?)?
    (?:(?:-(?P<post_implicit>\d+))|(?:[-_.]?(?P<post_label>post|rev|r)[-_.]?(?P<post_num>\d+)?))?
    (?:[-_.]?(?P<dev_label>dev)[-_.]?(?P<dev_num>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PRE_LABELS = {
    "a": "a", "alpha": "a",
    "b": "b", "beta": "b",
    "c": "rc", "rc": "rc", "pre": "rc", "preview": "rc",
}

_SPECIFIER_RE = re.compile(r"^\s*(?P<op>~=|==|!=|>=|<=|>|<)\s*(?P<version>[^\s,]+)\s*$")

ROOT = "<root>"


class InvalidVersion(ValueError):
    """Raised when a string is not a valid PEP 440 version."""


class InvalidSpecifier(ValueError):
    """Raised when a constraint string cannot be parsed."""


@total_ordering
@dataclass(frozen=True, eq=False)
class Version:
    """A parsed PEP 440 version ordered according to the specification."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: tuple[int | str, ...] = ()

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    @property
    def public(self) -> Version:
        """The version without its local segment."""
        return Version(self.epoch, self.release, self.pre, self.post, self.dev)

    def _key(self) -> tuple:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # A dev-only release sorts before every pre-release of that release.
        if self.pre is None and self.post is None and self.dev is not None:
            pre: tuple = (-1, "", 0)
        elif self.pre is None:
            pre = (1, "", 0)
        else:
            pre = (0, *self.pre)
        post = (-1, 0) if self.post is None else (0, self.post)
        dev = (1, 0) if self.dev is None else (0, self.dev)
        # Numeric local parts sort after alphanumeric ones.
        local = tuple((1, part, "") if isinstance(part, int) else (0, 0, part) for part in self.local)
        return (self.epoch, tuple(release), pre, post, dev, local)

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
        if self.local:
            text += "+" + ".".join(str(part) for part in self.local)
        return text


def parse_version(text: str) -> Version:
    """Parse ``text`` as a PEP 440 version, normalising alternative spellings."""
    match = _VERSION_RE.match(text)
    if match is None:
        raise InvalidVersion(f"invalid version: {text!r}")
    pre = None
    if match["pre_label"]:
        pre = (_PRE_LABELS[match["pre_label"].lower()], int(match["pre_num"] or 0))
    post = None
    if match["post_implicit"] is not None:
        post = int(match["post_implicit"])
    elif match["post_label"]:
        post = int(match["post_num"] or 0)
    dev = int(match["dev_num"] or 0) if match["dev_label"] else None
    local: tuple[int | str, ...] = ()
    if match["local"]:
        local = tuple(
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r"[-_.]", match["local"])
        )
    return Version(
        epoch=int(match["epoch"] or 0),
        release=tuple(int(part) for part in match["release"].split(".")),
        pre=pre,
        post=post,
        dev=dev,
        local=local,
    )


def _release_prefix_matches(version: Version, prefix: tuple[int, ...]) -> bool:
    padded = version.release + (0,) * max(0, len(prefix) - len(version.release))
    return padded[: len(prefix)] == prefix


def _same_release(left: Version, right: Version) -> bool:
    return Version(left.epoch, left.release) == Version(right.epoch, right.release)


@dataclass(frozen=True)
class Specifier:
    """A single comparison such as ``>=1.2`` or ``==1.4.*``."""

    operator: str
    version: str

    def contains(self, candidate: Version) -> bool:
        op = self.operator
        if op in ("==", "!=") and self.version.endswith(".*"):
            target = parse_version(self.version[:-2])
            matched = candidate.epoch == target.epoch and _release_prefix_matches(
                candidate, target.release
            )
            return matched if op == "==" else not matched
        target = parse_version(self.version)
        if op == "~=":
            prefix = target.release[:-1]
            return (
                candidate >= target
                and candidate.epoch == target.epoch
                and _release_prefix_matches(candidate, prefix)
            )
        # Local labels only take part in comparisons when the specifier names one.
        compared = candidate if target.local else candidate.public
        if op == "==":
            return compared == target
        if op == "!=":
            return compared != target
        if op == ">=":
            return compared >= target
        if op == "<=":
            return compared <= target
        # Exclusive bounds do not admit post-/pre-releases of the bound itself.
        if op == ">":
            return compared > target and not (
                target.post is None and candidate.post is not None and _same_release(candidate, target)
            )
        return compared < target and not (
            not target.is_prerelease and candidate.is_prerelease and _same_release(candidate, target)
        )

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class SpecifierSet:
    """A conjunction of specifiers; an empty set admits every version."""

    specifiers: tuple[Specifier, ...] = field(default_factory=tuple)

    def contains(self, candidate: Version) -> bool:
        return all(spec.contains(candidate) for spec in self.specifiers)

    def __str__(self) -> str:
        return ",".join(str(spec) for spec in self.specifiers) or "*"


def parse_specifiers(text: str) -> SpecifierSet:
    """Parse a comma separated constraint string; ``""`` and ``"*"`` match anything."""
    text = text.strip()
    if text in ("", "*"):
        return SpecifierSet()
    specifiers = []
    for chunk in text.split(","):
        match = _SPECIFIER_RE.match(chunk)
        if match is None:
            raise InvalidSpecifier(f"invalid specifier: {chunk.strip()!r}")
        op, version = match["op"], match["version"]
        wildcard = version.endswith(".*")
        if wildcard and op not in ("==", "!="):
            raise InvalidSpecifier(f"wildcard not allowed with {op}: {chunk.strip()!r}")
        try:
            parsed = parse_version(version[:-2] if wildcard else version)
        except InvalidVersion as exc:
            raise InvalidSpecifier(str(exc)) from exc
        if op == "~=" and len(parsed.release) < 2:
            raise InvalidSpecifier(f"~= requires at least two release segments: {chunk.strip()!r}")
        specifiers.append(Specifier(op, version))
    return SpecifierSet(tuple(specifiers))


def satisfies(version: str, constraint: str) -> bool:
    """Return whether ``version`` satisfies the ``constraint`` string."""
    return parse_specifiers(constraint).contains(parse_version(version))


def normalize_name(name: str) -> str:
    """Normalise a project name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower().strip()


PackageIndex = Mapping[str, Mapping[str, Mapping[str, str]]]
"""``{package: {version: {dependency: constraint}}}``."""


class ResolutionConflict(Exception):
    """Raised when no assignment of versions satisfies every constraint."""

    def __init__(self, explanations: Iterable[str]) -> None:
        self.explanations = tuple(explanations)
        lines = ["unable to resolve dependencies:"]
        lines.extend(f"  - {line}" for line in self.explanations)
        super().__init__("\n".join(lines))


_Constraints = dict[str, tuple[tuple[SpecifierSet, str], ...]]


class _Resolver:
    def __init__(self, index: PackageIndex) -> None:
        self._index: dict[str, dict[Version, Mapping[str, str]]] = {}
        for name, versions in index.items():
            bucket = self._index.setdefault(normalize_name(name), {})
            for version, deps in versions.items():
                bucket[parse_version(version)] = deps
        self.explanations: list[str] = []

    def _record(self, explanation: str) -> None:
        if explanation not in self.explanations:
            self.explanations.append(explanation)

    @staticmethod
    def _describe(constraints: tuple[tuple[SpecifierSet, str], ...]) -> str:
        return ", ".join(f"{spec} (from {source})" for spec, source in constraints)

    def solve(self, pinned: dict[str, Version], constraints: _Constraints) -> dict[str, Version] | None:
        pending = sorted(name for name in constraints if name not in pinned)
        if not pending:
            return pinned
        name = pending[0]
        wanted = constraints[name]
        if name not in self._index:
            self._record(f"{name} is not available (required by {self._describe(wanted)})")
            return None
        available = sorted(self._index[name], reverse=True)
        candidates = [v for v in available if all(spec.contains(v) for spec, _ in wanted)]
        if not candidates:
            self._record(
                f"no version of {name} satisfies {self._describe(wanted)}; "
                f"available: {', '.join(str(v) for v in sorted(available))}"
            )
            return None
        for version in candidates:
            source = f"{name} {version}"
            extended = dict(constraints)
            clash = None
            for dep, text in sorted(self._index[name][version].items()):
                dep_name = normalize_name(dep)
                spec = parse_specifiers(text)
                if dep_name in pinned and not spec.contains(pinned[dep_name]):
                    clash = (
                        f"{source} requires {dep_name}{spec} but {dep_name} {pinned[dep_name]} "
                        f"was already selected for {self._describe(constraints[dep_name])}"
                    )
                    break
                extended[dep_name] = extended.get(dep_name, ()) + ((spec, source),)
            if clash is not None:
                self._record(clash)
                continue
            result = self.solve({**pinned, name: version}, extended)
            if result is not None:
                return result
        return None


def resolve(requirements: Mapping[str, str], index: PackageIndex) -> dict[str, Version]:
    """Resolve ``requirements`` (``{name: constraint}``) against ``index``.

    Packages are decided in name order and candidates are tried from the
    highest version down, backtracking whenever a choice leads to a dead end,
    so the result is deterministic.  The returned mapping is keyed by
    normalised name and sorted alphabetically.
    """
    constraints: _Constraints = {}
    for name, text in sorted(requirements.items()):
        key = normalize_name(name)
        constraints[key] = constraints.get(key, ()) + ((parse_specifiers(text), ROOT),)
    resolver = _Resolver(index)
    result = resolver.solve({}, constraints)
    if result is None:
        raise ResolutionConflict(resolver.explanations)
    return dict(sorted(result.items()))
