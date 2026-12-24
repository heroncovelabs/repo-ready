"""Deterministic PEP 440 version parsing, constraint evaluation and backtracking resolution.

Only the Python standard library is used.  Versions are parsed into
``Version`` objects that compare according to a simplified PEP 440 ordering:

* ``epoch`` (``N!``) first, then the release segment (trailing zeros ignored);
* pre-releases (``a``, ``b``, ``rc``) sort before the final release;
* ``.devN`` sorts before everything else of the same base version;
* ``.postN`` sorts after the final release.

Constraint clauses are ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=``,
plus ``==X.*`` / ``!=X.*`` prefix matches.  Clauses are comma separated and
all must hold.

``resolve`` performs a depth-first backtracking search over a package index,
trying the highest compatible version of each package first, so the result is
deterministic.  When no assignment exists, ``ResolutionError`` carries a
human-readable explanation of the conflict.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "Version",
    "Specifier",
    "Requirement",
    "ResolutionError",
    "parse_version",
    "parse_specifier_set",
    "parse_requirement",
    "normalize_name",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    ^v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?:[-_.]?(?P<pre_tag>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_num>[0-9]+)?)?
    (?:(?:-(?P<post_implicit>[0-9]+))|(?:[-_.]?(?P<post_tag>post|rev|r)[-_.]?(?P<post_num>[0-9]+)?))?
    (?:[-_.]?(?P<dev_tag>dev)[-_.]?(?P<dev_num>[0-9]+)?)?
    $
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}
_CLAUSE_RE = re.compile(r"^\s*(===|~=|==|!=|<=|>=|<|>)?\s*([^\s,]+)\s*$")
_NAME_SEP_RE = re.compile(r"[-_.]+")
_REQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*?)\s*$")
_OPS = ("~=", "===", "==", "!=", "<=", ">=", "<", ">")


class ResolutionError(Exception):
    """Raised when no assignment satisfies every requirement."""


@dataclass(frozen=True)
class Version:
    """A parsed PEP 440 version with a total, deterministic ordering."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[int, int] | None
    post: int | None
    dev: int | None
    text: str

    def _key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        # Pre-release rank: dev-only versions sort before any pre-release of the same base.
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple[int, ...] = (-1, 0)
        elif self.pre is None:
            pre_key = (3, 0)  # final or post release sorts after pre-releases
        else:
            pre_key = (self.pre[0], self.pre[1])
        post_key = -1 if self.post is None else self.post
        dev_key = float("inf") if self.dev is None else self.dev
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
        return self.text


def parse_version(text: str) -> Version:
    """Parse a PEP 440 version string.

    Raises ``ValueError`` for empty or malformed input.
    """
    if not isinstance(text, str):
        raise ValueError(f"version must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise ValueError("version must not be empty")
    match = _VERSION_RE.match(stripped)
    if match is None:
        raise ValueError(f"malformed version: {text!r}")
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
        release=tuple(int(part) for part in match.group("release").split(".")),
        pre=pre,
        post=post,
        dev=dev,
        text=stripped,
    )


@dataclass(frozen=True)
class Specifier:
    """A single constraint clause such as ``>=1.2`` or ``~=2.2``."""

    op: str
    version: str
    prefix: bool = False  # True for ``==X.*`` / ``!=X.*``

    def contains(self, candidate: Version) -> bool:
        """Return whether ``candidate`` satisfies this clause."""
        if self.op == "===":
            return candidate.text == self.version
        target = parse_version(self.version)
        if self.prefix:
            width = len(target.release)
            padded = (candidate.release + (0,) * width)[:width]
            matched = candidate.epoch == target.epoch and padded == target.release
            return matched if self.op == "==" else not matched
        if self.op == "==":
            return candidate == target
        if self.op == "!=":
            return candidate != target
        if self.op == ">=":
            return candidate >= target
        if self.op == "<=":
            return candidate <= target
        if self.op == ">":
            return candidate > target
        if self.op == "<":
            return candidate < target
        # Compatible release: >= V and matches the prefix of V without its last component.
        return candidate >= target and _prefix_match(candidate, target)

    def __str__(self) -> str:
        return f"{self.op}{self.version}"


def _prefix_match(candidate: Version, target: Version) -> bool:
    width = len(target.release) - 1
    padded = (candidate.release + (0,) * width)[:width]
    return candidate.epoch == target.epoch and padded == target.release[:width]


def parse_specifier_set(text: str) -> tuple[Specifier, ...]:
    """Parse comma separated clauses such as ``>=1.0,<2``.

    An empty or ``*`` string means "any version" and yields an empty tuple.
    Raises ``ValueError`` for malformed clauses, empty clauses or ``~=`` with a
    single release component.
    """
    if not isinstance(text, str):
        raise ValueError(f"specifier must be a string, got {type(text).__name__}")
    spec = text.strip()
    if spec in ("", "*"):
        return ()
    clauses: list[Specifier] = []
    for raw in spec.split(","):
        match = _CLAUSE_RE.fullmatch(raw)
        if match is None:
            raise ValueError(f"malformed specifier clause: {raw.strip()!r}")
        op = match.group(1) or "=="
        version = match.group(2)
        if op == "===":
            clauses.append(Specifier("===", version))
            continue
        if version.endswith(".*"):
            if op not in ("==", "!="):
                raise ValueError(f"wildcard only allowed with == or !=: {raw.strip()!r}")
            base = version[:-2]
            parse_version(base)
            clauses.append(Specifier(op, base, prefix=True))
            continue
        parsed = parse_version(version)
        if op == "~=" and len(parsed.release) < 2:
            raise ValueError(f"~= requires at least two release components: {version!r}")
        clauses.append(Specifier(op, version))
    return tuple(clauses)


def normalize_name(name: str) -> str:
    """Normalise a distribution name per PEP 503."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("package name must be a non-empty string")
    return _NAME_SEP_RE.sub("-", name.strip()).lower()


@dataclass(frozen=True)
class Requirement:
    """A package name with its specifier clauses."""

    name: str
    specifiers: tuple[Specifier, ...] = ()

    def allows(self, version: Version) -> bool:
        return all(spec.contains(version) for spec in self.specifiers)

    def __str__(self) -> str:
        return self.name + ",".join(str(spec) for spec in self.specifiers)


def parse_requirement(text: str) -> Requirement:
    """Parse ``name[extras] (specifier)`` into a :class:`Requirement`.

    Raises ``ValueError`` for an empty or malformed requirement string.
    """
    if not isinstance(text, str):
        raise ValueError(f"requirement must be a string, got {type(text).__name__}")
    body = text.split(";", 1)[0].strip()
    if not body:
        raise ValueError("requirement must not be empty")
    match = _REQ_RE.fullmatch(body)
    if match is None:
        raise ValueError(f"malformed requirement: {text!r}")
    name = normalize_name(match.group(1))
    specifiers = parse_specifier_set(match.group(2))
    return Requirement(name, specifiers)


# Index: normalised-name -> {version text: {normalised dependency name: specifier text}}
_Index = Mapping[str, Mapping[str, Mapping[str, str]]]


def resolve(
    roots: Sequence[str],
    index: _Index,
    *,
    max_steps: int = 10000,
) -> dict[str, Version]:
    """Resolve ``roots`` against ``index`` with backtracking.

    ``index`` maps a package name to its available versions; each version maps
    its own dependencies (name -> specifier text).  Versions are tried from
    highest to lowest, so the first complete assignment found is the highest
    compatible one.  The result maps normalised names to chosen versions and
    is returned with names sorted.

    Raises ``ResolutionError`` with an explanation when no assignment exists
    or the search exceeds ``max_steps`` attempts.
    """
    if not isinstance(roots, Sequence) or isinstance(roots, str):
        raise ValueError("roots must be a sequence of requirement strings")
    if not roots:
        raise ValueError("at least one root requirement is required")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    # Parse all index data once, sorted highest version first.
    parsed_index: dict[str, list[tuple[Version, dict[str, tuple[Specifier, ...]]]]] = {}
    for raw_name, versions in index.items():
        name = normalize_name(raw_name)
        entries = []
        for version_text, deps in versions.items():
            version = parse_version(version_text)
            dep_specs = {
                normalize_name(dep): parse_specifier_set(spec) for dep, spec in deps.items()
            }
            entries.append((version, dep_specs))
        entries.sort(key=lambda item: item[0], reverse=True)
        parsed_index[name] = entries

    chosen: dict[str, Version] = {}
    conflicts: list[str] = []
    steps = 0

    def search(pending: list[tuple[str, Requirement]]) -> bool:
        nonlocal steps
        if not pending:
            return True
        source, req = pending[0]
        rest = pending[1:]
        if req.name in chosen:
            if req.allows(chosen[req.name]):
                return search(rest)
            conflicts.append(
                f"{source} requires {req} but {req.name}=={chosen[req.name].text} was selected"
            )
            return False
        candidates = parsed_index.get(req.name, [])
        if not candidates:
            conflicts.append(f"{source} requires {req} but no versions of {req.name} exist")
            return False
        rejected = 0
        for version, deps in candidates:
            steps += 1
            if steps > max_steps:
                raise ResolutionError(f"resolution exceeded {max_steps} steps")
            if not req.allows(version):
                rejected += 1
                continue
            chosen[req.name] = version
            new_pending = [
                (f"{req.name}=={version.text}", Requirement(dep, specs))
                for dep, specs in sorted(deps.items())
            ]
            if search(new_pending + rest):
                return True
            del chosen[req.name]
        if rejected == len(candidates):
            conflicts.append(f"{source} requires {req} but no version of {req.name} matches")
        return False

    pending_roots = [("root", parse_requirement(text)) for text in roots]
    if not search(pending_roots):
        raise ResolutionError("unsatisfiable requirements: " + "; ".join(conflicts))
    return {name: chosen[name] for name in sorted(chosen)}
