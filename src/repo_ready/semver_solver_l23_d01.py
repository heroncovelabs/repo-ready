"""PEP 440 version parsing, specifier evaluation and backtracking resolution.

Standard library only. The module provides:

* :func:`parse_version` returning an immutable :class:`Version` whose ordering
  follows PEP 440 (epochs, release segments with trailing zeros ignored,
  pre-, post- and development releases, local labels).
* :func:`parse_specifier` returning a :class:`SpecifierSet` built from the
  comma separated clauses ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and
  ``~=``.  Wildcards such as ``==1.*`` are not supported and are rejected.
* :func:`resolve` which selects, for every package reachable from the root
  requirements, the highest version that satisfies all constraints collected
  so far, backtracking to the next candidate when a branch is unsatisfiable.
  Failures raise :class:`UnsatisfiableError` with a chain explaining which
  constraint rejected which candidate.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "SpecifierError",
    "SpecifierSet",
    "UnsatisfiableError",
    "Version",
    "VersionError",
    "normalize_name",
    "parse_specifier",
    "parse_version",
    "resolve",
]


class VersionError(ValueError):
    """Raised for malformed or empty version strings."""


class SpecifierError(ValueError):
    """Raised for malformed or empty specifier strings."""


class UnsatisfiableError(ValueError):
    """Raised when no assignment of versions satisfies the requirements."""


_VERSION_RE = re.compile(
    r"""
    ^v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_tag>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_num>\d*))?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?:post|rev|r)[-_.]?(?P<post_num>\d*))?
    (?:[-_.]?dev[-_.]?(?P<dev_num>\d*))?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    $
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_RANK = {
    "a": 0,
    "alpha": 0,
    "b": 1,
    "beta": 1,
    "c": 2,
    "rc": 2,
    "pre": 2,
    "preview": 2,
}
_PRE_LABEL = ("a", "b", "rc")
_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_SEPARATOR_RE = re.compile(r"[-_.]+")
_CLAUSE_RE = re.compile(r"^(~=|===|==|!=|<=|>=|<|>)\s*(\S+)$")


def _make_key(epoch, release, pre, post, dev, local):
    """Build a totally ordered comparison key following PEP 440."""
    trimmed = list(release)
    while len(trimmed) > 1 and trimmed[-1] == 0:
        trimmed.pop()
    if pre is None and post is None and dev is not None:
        pre_key = (0, 0, 0)  # "X.devN" sorts before any pre-release of X
    elif pre is None:
        pre_key = (2, 0, 0)  # a final release sorts after all pre-releases
    else:
        pre_key = (1, pre[0], pre[1])
    post_key = (0, 0) if post is None else (1, post)
    dev_key = (1, 0) if dev is None else (0, dev)  # no dev sorts after dev
    if local is None:
        local_key = (0, ())
    else:
        parts = tuple(
            (1, int(part), "") if part.isdigit() else (0, 0, part) for part in local
        )
        local_key = (1, parts)
    return (epoch, tuple(trimmed), pre_key, post_key, dev_key, local_key)


class Version:
    """An immutable PEP 440 version.

    Equality and ordering are defined by PEP 440 rules, so ``1.0`` equals
    ``1.0.0`` and ``1.0a1 < 1.0``.  Instances are created with
    :func:`parse_version`.
    """

    __slots__ = ("epoch", "release", "pre", "post", "dev", "local", "_key")

    def __init__(
        self,
        epoch: int,
        release: tuple[int, ...],
        pre: tuple[int, int] | None,
        post: int | None,
        dev: int | None,
        local: tuple[str, ...] | None,
    ) -> None:
        self.epoch = epoch
        self.release = release
        self.pre = pre
        self.post = post
        self.dev = dev
        self.local = local
        self._key = _make_key(epoch, release, pre, post, dev, local)

    def __str__(self) -> str:
        out = f"{self.epoch}!" if self.epoch else ""
        out += ".".join(str(part) for part in self.release)
        if self.pre is not None:
            out += f"{_PRE_LABEL[self.pre[0]]}{self.pre[1]}"
        if self.post is not None:
            out += f".post{self.post}"
        if self.dev is not None:
            out += f".dev{self.dev}"
        if self.local is not None:
            out += "+" + ".".join(self.local)
        return out

    def __repr__(self) -> str:
        return f"Version({str(self)!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __hash__(self) -> int:
        return hash(self._key)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key < other._key

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key <= other._key

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key > other._key

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key >= other._key


def parse_version(text: str) -> Version:
    """Parse a PEP 440 version string.

    Raises :class:`VersionError` for non-strings, empty or blank strings and
    anything that does not match the PEP 440 grammar.
    """
    if not isinstance(text, str):
        raise VersionError(f"version must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise VersionError("version must not be empty")
    match = _VERSION_RE.match(stripped)
    if match is None:
        raise VersionError(f"invalid PEP 440 version: {text!r}")
    release = tuple(int(part) for part in match["release"].split("."))
    pre = None
    if match["pre_tag"]:
        pre = (_PRE_RANK[match["pre_tag"].lower()], int(match["pre_num"] or 0))
    post = None
    if match["post_implicit"] is not None:
        post = int(match["post_implicit"])
    elif match["post_num"] is not None:
        post = int(match["post_num"] or 0)
    dev = None
    if match["dev_num"] is not None:
        dev = int(match["dev_num"] or 0)
    local = None
    if match["local"]:
        local = tuple(
            re.split(r"[-_.]", match["local"].lower())
        )
    return Version(int(match["epoch"] or 0), release, pre, post, dev, local)


def normalize_name(name: str) -> str:
    """Normalise a distribution name per PEP 503 (lowercase, runs of ``-_.`` -> ``-``)."""
    if not isinstance(name, str):
        raise ValueError(f"name must be a string, got {type(name).__name__}")
    stripped = name.strip()
    if not stripped or _NAME_RE.match(stripped) is None:
        raise ValueError(f"invalid package name: {name!r}")
    return _SEPARATOR_RE.sub("-", stripped).lower()


@dataclass(frozen=True)
class _Clause:
    op: str
    version: Version
    text: str

    def allows(self, candidate: Version) -> bool:
        if self.op == "==":
            return candidate == self.version
        if self.op == "===":
            return str(candidate) == str(self.version)
        if self.op == "!=":
            return candidate != self.version
        if self.op == ">=":
            return candidate >= self.version
        if self.op == "<=":
            return candidate <= self.version
        if self.op == ">":
            return candidate > self.version and not _is_local_of(candidate, self.version)
        if self.op == "<":
            return candidate < self.version and not _is_prerelease_of_higher(
                candidate, self.version
            )
        # compatible release: >= V and == V.* (all but last release segment)
        if candidate < self.version:
            return False
        prefix = self.version.release[:-1]
        return candidate.release[: len(prefix)] == prefix


def _is_local_of(candidate: Version, bound: Version) -> bool:
    """True when ``candidate`` is a local build (``+label``) of ``bound``."""
    return (
        candidate.local is not None
        and bound.local is None
        and candidate.epoch == bound.epoch
        and candidate.release == bound.release
        and candidate.pre == bound.pre
        and candidate.post == bound.post
        and candidate.dev == bound.dev
    )


def _is_prerelease_of_higher(candidate: Version, bound: Version) -> bool:
    return candidate.release == bound.release and candidate.pre is not None and bound.pre is None


class SpecifierSet:
    """A conjunction of version clauses such as ``>=1.2,<2``."""

    __slots__ = ("_clauses", "_text")

    def __init__(self, clauses: tuple[_Clause, ...], text: str) -> None:
        self._clauses = clauses
        self._text = text

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"SpecifierSet({self._text!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpecifierSet):
            return NotImplemented
        return self._clauses == other._clauses

    def __hash__(self) -> int:
        return hash(self._clauses)

    def contains(self, version: Version | str) -> bool:
        """Return True when ``version`` satisfies every clause."""
        candidate = version if isinstance(version, Version) else parse_version(version)
        return all(clause.allows(candidate) for clause in self._clauses)

    def first_violation(self, version: Version) -> str | None:
        """Return the text of the first clause rejecting ``version``, else None."""
        for clause in self._clauses:
            if not clause.allows(version):
                return clause.text
        return None


def parse_specifier(text: str) -> SpecifierSet:
    """Parse a comma separated PEP 440 specifier set.

    Whitespace around clauses is ignored.  Raises :class:`SpecifierError` for
    empty input, empty clauses, unknown operators, wildcards, and invalid
    versions.  ``~=`` requires at least two release segments.
    """
    if not isinstance(text, str):
        raise SpecifierError(f"specifier must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise SpecifierError("specifier must not be empty")
    clauses: list[_Clause] = []
    for raw in stripped.split(","):
        piece = raw.strip()
        if not piece:
            raise SpecifierError(f"empty clause in specifier {text!r}")
        match = _CLAUSE_RE.match(piece)
        if match is None:
            raise SpecifierError(f"invalid specifier clause: {piece!r}")
        op, raw_version = match.group(1), match.group(2)
        if "*" in raw_version:
            raise SpecifierError(f"wildcards are not supported: {piece!r}")
        try:
            version = parse_version(raw_version)
        except VersionError as exc:
            raise SpecifierError(f"invalid version in clause {piece!r}: {exc}") from exc
        if op == "~=" and len(version.release) < 2:
            raise SpecifierError(f"~= needs at least two release segments: {piece!r}")
        clauses.append(_Clause(op, version, piece))
    return SpecifierSet(tuple(clauses), ", ".join(c.text for c in clauses))


@dataclass(frozen=True)
class Resolution:
    """The selected version per package, in sorted name order."""

    selected: Mapping[str, Version]

    def as_strings(self) -> dict[str, str]:
        return {name: str(self.selected[name]) for name in sorted(self.selected)}


def resolve(
    requirements: Mapping[str, str],
    index: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> Resolution:
    """Resolve root ``requirements`` against an ``index`` of available packages.

    ``requirements`` maps a package name to a specifier string.  ``index``
    maps a package name to ``{version: {dependency: specifier}}``.  Candidates
    are tried highest first; when a branch fails the resolver backtracks to
    the next candidate.  The result is deterministic.

    Raises :class:`UnsatisfiableError` with an explanation chain when no
    assignment exists, and :class:`SpecifierError` / :class:`VersionError`
    for malformed input.
    """
    if not isinstance(requirements, Mapping):
        raise TypeError("requirements must be a mapping of name to specifier")
    if not isinstance(index, Mapping):
        raise TypeError("index must be a mapping of name to versions")
    roots: dict[str, SpecifierSet] = {}
    for name, spec in requirements.items():
        roots[normalize_name(name)] = parse_specifier(spec)

    candidates: dict[str, list[tuple[Version, str, dict[str, SpecifierSet]]]] = {}
    for raw_name, versions in index.items():
        name = normalize_name(raw_name)
        entries = []
        for raw_version, deps in versions.items():
            version = parse_version(raw_version)
            parsed_deps = {
                normalize_name(dep): parse_specifier(spec) for dep, spec in deps.items()
            }
            entries.append((version, str(raw_version), parsed_deps))
        entries.sort(key=lambda entry: entry[0], reverse=True)
        candidates[name] = entries

    chosen: dict[str, Version] = {}
    why: list[str] = []
    constraints: dict[str, list[tuple[SpecifierSet, str]]] = {
        name: [(spec, "requirement")] for name, spec in roots.items()
    }

    def solve(pending: list[str], depth_reason: str) -> bool:
        if not pending:
            return True
        name, rest = pending[0], pending[1:]
        if name in chosen:
            version = chosen[name]
            for spec, origin in constraints.get(name, []):
                if not spec.contains(version):
                    why.append(
                        f"{name} {version} conflicts with '{spec}' required by {origin}"
                    )
                    return False
            return solve(rest, depth_reason)
        options = candidates.get(name)
        if options is None:
            why.append(f"no package named {name!r} is available (needed by {depth_reason})")
            return False
        specs = constraints.get(name, [])
        for version, _raw, deps in options:
            reject = None
            for spec, origin in specs:
                if not spec.contains(version):
                    reject = f"{name} {version} rejected by '{spec}' from {origin}"
                    break
            if reject is not None:
                why.append(reject)
                continue
            added: list[str] = []
            saved = {k: list(v) for k, v in constraints.items()}
            chosen[name] = version
            for dep, spec in deps.items():
                constraints.setdefault(dep, []).append((spec, f"{name} {version}"))
                added.append(dep)
            new_pending = list(rest)
            for dep in added:
                if dep not in new_pending and dep not in chosen:
                    new_pending.append(dep)
                elif dep in chosen and dep not in new_pending:
                    new_pending.append(dep)
            if solve(new_pending, f"{name} {version}"):
                return True
            del chosen[name]
            constraints.clear()
            constraints.update(saved)
        return False

    initial = sorted(roots)
    for name in initial:
        constraints.setdefault(name, [])
    if not solve(initial, "requirements"):
        detail = "; ".join(why[-10:]) if why else "no candidate versions"
        raise UnsatisfiableError(f"no resolution satisfies the requirements: {detail}")
    return Resolution({name: chosen[name] for name in sorted(chosen)})
