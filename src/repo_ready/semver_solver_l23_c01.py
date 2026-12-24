"""PEP 440 version parsing, specifiers and deterministic backtracking resolution.

Pure standard library.

* :func:`parse_version` parses a PEP 440 version (epoch, release, pre-release
  ``a``/``b``/``rc``, post-release, dev-release and local label) into a
  :class:`Version` that orders according to PEP 440.
* :class:`Specifier` holds comma separated clauses using ``==``, ``!=``,
  ``>=``, ``<=``, ``>``, ``<``, ``~=`` and ``==X.*`` / ``!=X.*`` wildcards.
  An empty specifier matches every version.
* :func:`resolve` selects one version per package so that every constraint
  across the transitive graph holds. It prefers the highest compatible
  version, backtracks over earlier choices when a package has no compatible
  candidate left, and raises :class:`UnsatisfiableError` with an explanation
  of the first conflict when no assignment exists.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping
from typing import Iterable

__all__ = [
    "Specifier",
    "UnsatisfiableError",
    "Version",
    "normalize_name",
    "parse_version",
    "resolve",
]

_VERSION_RE = re.compile(
    r"""
    ^v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_tag>alpha|a|beta|b|preview|pre|rc|c)[-_.]?(?P<pre_num>\d+)?)?
    (?:-(?P<post_implicit>\d+)|[-_.]?(?P<post_tag>post|rev|r)[-_.]?(?P<post_num>\d+)?)?
    (?:[-_.]?(?P<dev_tag>dev)[-_.]?(?P<dev_num>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    $
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}
_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_CLAUSE_OPS = ("===", "~=", "==", "!=", "<=", ">=", "<", ">")
_SEPARATOR_RE = re.compile(r"[-_.]+")


class UnsatisfiableError(ValueError):
    """Raised by :func:`resolve` when no assignment satisfies every constraint."""


@functools.total_ordering
class Version:
    """A PEP 440 version. Equality and ordering follow PEP 440 (``1.0 == 1.0.0``)."""

    __slots__ = ("epoch", "release", "pre", "post", "dev", "local", "_key", "_text")

    def __init__(
        self,
        epoch: int,
        release: tuple[int, ...],
        pre: tuple[int, int] | None,
        post: int | None,
        dev: int | None,
        local: tuple[str, ...] | None,
        text: str,
    ) -> None:
        self.epoch = epoch
        self.release = release
        self.pre = pre
        self.post = post
        self.dev = dev
        self.local = local
        self._text = text
        self._key = self._make_key()

    def _make_key(self) -> tuple[object, ...]:
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple[int, ...] = (0,)
        elif self.pre is None:
            pre_key = (2,)
        else:
            pre_key = (1, self.pre[0], self.pre[1])
        post_key: tuple[int, ...] = (0,) if self.post is None else (1, self.post)
        dev_key: tuple[int, ...] = (1,) if self.dev is None else (0, self.dev)
        if self.local is None:
            local_key: tuple[object, ...] = (0,)
        else:
            local_key = (1,) + tuple(
                (1, int(seg), "") if seg.isdigit() else (0, 0, seg) for seg in self.local
            )
        return (self.epoch, tuple(release), pre_key, post_key, dev_key, local_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key == other._key

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key < other._key

    def __hash__(self) -> int:
        return hash(self._key)

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"Version({self._text!r})"


def parse_version(text: object) -> Version:
    """Parse a PEP 440 version string, raising ``ValueError`` when malformed."""
    if not isinstance(text, str):
        raise ValueError(f"version must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise ValueError("version must not be empty")
    match = _VERSION_RE.match(stripped)
    if match is None:
        raise ValueError(f"invalid PEP 440 version: {text!r}")
    release = tuple(int(part) for part in match.group("release").split("."))
    pre = None
    if match.group("pre_tag"):
        pre = (_PRE_RANK[match.group("pre_tag").lower()], int(match.group("pre_num") or 0))
    post = None
    if match.group("post_implicit") is not None:
        post = int(match.group("post_implicit"))
    elif match.group("post_tag"):
        post = int(match.group("post_num") or 0)
    dev = None
    if match.group("dev_tag"):
        dev = int(match.group("dev_num") or 0)
    local = None
    if match.group("local"):
        local = tuple(_SEPARATOR_RE.split(match.group("local").lower()))
    return Version(
        int(match.group("epoch") or 0), release, pre, post, dev, local, stripped
    )


def normalize_name(name: object) -> str:
    """Return the PEP 503 normalised form of a project name."""
    if not isinstance(name, str):
        raise ValueError(f"package name must be a string, got {type(name).__name__}")
    if not _NAME_RE.match(name):
        raise ValueError(f"invalid package name: {name!r}")
    return _SEPARATOR_RE.sub("-", name).lower()


class _Clause:
    __slots__ = ("op", "version", "prefix", "text")

    def __init__(self, op: str, version: Version, prefix: tuple[int, ...] | None, text: str):
        self.op = op
        self.version = version
        self.prefix = prefix
        self.text = text

    def matches(self, candidate: Version) -> bool:
        if self.prefix is not None:
            same = candidate.epoch == self.version.epoch and (
                candidate.release[: len(self.prefix)] == self.prefix
            )
            if self.op == "!=":
                return not same
            if self.op == "~=":
                return candidate >= self.version and same
            return same
        if self.op == "==":
            return candidate == self.version
        if self.op == "!=":
            return candidate != self.version
        if self.op == ">=":
            return candidate >= self.version
        if self.op == "<=":
            return candidate <= self.version
        if self.op == ">":
            return candidate > self.version
        return candidate < self.version


class Specifier:
    """A comma separated set of PEP 440 clauses. Empty text matches everything."""

    __slots__ = ("_clauses", "_text")

    def __init__(self, text: str) -> None:
        if not isinstance(text, str):
            raise ValueError(f"specifier must be a string, got {type(text).__name__}")
        self._text = text.strip()
        self._clauses: tuple[_Clause, ...] = ()
        if self._text:
            self._clauses = tuple(_parse_clause(part) for part in self._text.split(","))

    def contains(self, version: Version | str) -> bool:
        """Return True when ``version`` satisfies every clause."""
        candidate = version if isinstance(version, Version) else parse_version(version)
        return all(clause.matches(candidate) for clause in self._clauses)

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"Specifier({self._text!r})"


def _parse_clause(raw: str) -> _Clause:
    text = raw.strip()
    if not text:
        raise ValueError("empty clause in specifier")
    op = next((candidate for candidate in _CLAUSE_OPS if text.startswith(candidate)), None)
    if op is None:
        raise ValueError(f"clause {text!r} must start with an operator")
    if op == "===":
        raise ValueError("arbitrary equality (===) is not supported")
    body = text[len(op):].strip()
    if body.endswith(".*"):
        if op not in ("==", "!="):
            raise ValueError(f"wildcard only allowed with == or != in {text!r}")
        base = parse_version(body[:-2])
        if base.pre is not None or base.post is not None or base.dev is not None or base.local:
            raise ValueError(f"wildcard requires a plain release in {text!r}")
        return _Clause(op, base, base.release, text)
    version = parse_version(body)
    if op == "~=":
        if len(version.release) < 2:
            raise ValueError(f"~= requires at least two release components in {text!r}")
        return _Clause(op, version, version.release[:-1], text)
    return _Clause(op, version, None, text)


# ---------------------------------------------------------------------------
# Backtracking resolution
# ---------------------------------------------------------------------------

_Index = dict[str, dict[Version, dict[str, Specifier]]]
_Constraints = dict[str, list[tuple[str, Specifier]]]


def resolve(
    requirements: Mapping[str, str],
    index: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> dict[str, str]:
    """Resolve ``requirements`` against ``index`` and return ``{name: version}``.

    ``index`` maps a package name to ``{version: {dependency: specifier}}``.
    Packages are decided in sorted name order and candidates are tried from
    the highest version down; conflicts trigger backtracking. The result is
    deterministic. Raises :class:`UnsatisfiableError` when no assignment works.
    """
    constraints: _Constraints = {}
    for name, spec in _items(requirements, "requirements"):
        constraints.setdefault(normalize_name(name), []).append(("root", Specifier(spec)))
    parsed_index = _parse_index(index)
    failures: list[str] = []
    solution = _solve(parsed_index, constraints, {}, failures)
    if solution is None:
        reason = failures[0] if failures else "no assignment satisfies the requirements"
        raise UnsatisfiableError(f"unsatisfiable: {reason}")
    return {name: str(version) for name, version in sorted(solution.items())}


def _items(mapping: object, label: str) -> list[tuple[str, str]]:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{label} must be a mapping")
    result: list[tuple[str, str]] = []
    for name, spec in mapping.items():
        if not isinstance(spec, str):
            raise ValueError(f"specifier for {name!r} must be a string")
        result.append((name, spec))
    return result


def _parse_index(index: Mapping[str, Mapping[str, Mapping[str, str]]]) -> _Index:
    parsed: _Index = {}
    for name, versions in index.items():
        key = normalize_name(name)
        if not isinstance(versions, Mapping):
            raise ValueError(f"index entry for {name!r} must be a mapping")
        entry: dict[Version, dict[str, Specifier]] = {}
        for text, deps in versions.items():
            version = parse_version(text)
            entry[version] = {
                normalize_name(dep): Specifier(spec) for dep, spec in _items(deps, "dependencies")
            }
        parsed[key] = entry
    return parsed


def _solve(
    index: _Index,
    constraints: _Constraints,
    pins: dict[str, Version],
    failures: list[str],
) -> dict[str, Version] | None:
    pending = sorted(name for name in constraints if name not in pins)
    if not pending:
        return dict(pins)
    name = pending[0]
    reqs = constraints[name]
    versions = index.get(name)
    if versions is None:
        failures.append(f"no index entry for {name!r} (required by {_describe(reqs)})")
        return None
    candidates = sorted(
        (v for v in versions if all(spec.contains(v) for _, spec in reqs)), reverse=True
    )
    if not candidates:
        available = ", ".join(str(v) for v in sorted(versions)) or "none"
        failures.append(
            f"no version of {name!r} satisfies all constraints ({_describe(reqs)}); "
            f"available: {available}"
        )
        return None
    for version in candidates:
        deps = versions[version]
        conflict = next(
            (
                dep
                for dep, spec in deps.items()
                if dep in pins and not spec.contains(pins[dep])
            ),
            None,
        )
        if conflict is not None:
            failures.append(
                f"{name}=={version} requires {conflict} {deps[conflict]} "
                f"but {conflict}=={pins[conflict]} is already pinned"
            )
            continue
        new_constraints: _Constraints = {key: list(value) for key, value in constraints.items()}
        for dep, spec in deps.items():
            new_constraints.setdefault(dep, []).append((f"{name}=={version}", spec))
        result = _solve(index, new_constraints, {**pins, name: version}, failures)
        if result is not None:
            return result
    return None


def _describe(reqs: Iterable[tuple[str, Specifier]]) -> str:
    parts = []
    for source, spec in reqs:
        parts.append(f"{source} requires {spec if str(spec) else '(any)'}")
    return "; ".join(parts)
