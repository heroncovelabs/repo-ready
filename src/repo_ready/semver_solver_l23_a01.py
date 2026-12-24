"""Deterministic PEP 440-style version parsing, constraint evaluation and resolution.

Pure standard library. Public surface:

- ``Version``: parsed release version (``release`` tuple, optional pre/post/dev
  segments are not modelled; a trailing ``.postN``, ``.devN`` or ``aN``/``bN``/
  ``rcN`` suffix is accepted and ordered as PEP 440 does for those segments).
- ``parse_version(text)``: strict parser, raises ``ValueError`` on malformed input.
- ``Constraint`` / ``parse_specifier(text)``: comma-separated specifier sets using
  ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<`` and ``~=``.
- ``resolve(root, index)``: backtracking resolver choosing the highest compatible
  version of each package across a transitive graph; raises ``ResolutionError``
  with a conflict explanation when no assignment exists.

Determinism: candidate lists are sorted, and the resolver always picks the
highest candidate first, so repeated runs give identical results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

__all__ = [
    "Version",
    "Constraint",
    "ResolutionError",
    "parse_version",
    "parse_specifier",
    "satisfies",
    "resolve",
]

_VERSION_RE = re.compile(
    r"^(?:(?P<epoch>[0-9]+)!)?"
    r"(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?P<pre>(?:a|b|rc)[0-9]+)?"
    r"(?:\.post[0-9]+)?"
    r"(?:\.dev[0-9]+)?$"
)
_PRE_RE = re.compile(r"(a|b|rc)([0-9]+)$")
_PRE_RANK = {"a": 0, "b": 1, "rc": 2}
_SPEC_RE = re.compile(r"^\s*(===|==|!=|~=|>=|<=|>|<)\s*([^\s,]+)\s*$")
_OPERATORS = ("===", "==", "!=", "~=", ">=", "<=", ">", "<")


@dataclass(frozen=True)
class Version:
    """A parsed version. Ordering follows PEP 440 for release, pre-release and dev parts."""

    text: str
    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None
    post: int | None
    dev: int | None

    def _key(self) -> tuple:
        # Trailing zeros in the release do not matter (1.0 == 1.0.0).
        release = list(self.release)
        while len(release) > 1 and release[-1] == 0:
            release.pop()
        if self.pre is None and self.dev is not None and self.post is None:
            pre_key: tuple = (-1,)  # a dev release sorts before any pre-release of the same base
        elif self.pre is None:
            pre_key = (3,)  # no pre-release sorts after pre-releases
        else:
            pre_key = (_PRE_RANK[self.pre[0]], self.pre[1])
        post_key = (-1,) if self.post is None else (self.post,)
        dev_key = (1,) if self.dev is None else (0, self.dev)
        return (self.epoch, tuple(release), pre_key, post_key, dev_key)

    def __lt__(self, other: "Version") -> bool:
        return self._key() < other._key()

    def __le__(self, other: "Version") -> bool:
        return self._key() <= other._key()

    def __gt__(self, other: "Version") -> bool:
        return self._key() > other._key()

    def __ge__(self, other: "Version") -> bool:
        return self._key() >= other._key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        return self.text


def parse_version(text: object) -> Version:
    """Parse a PEP 440-style version string, raising ``ValueError`` when malformed."""
    if not isinstance(text, str):
        raise ValueError(f"version must be a string, got {type(text).__name__}")
    raw = text.strip()
    if not raw:
        raise ValueError("version must not be empty")
    lowered = raw.lower()
    match = _VERSION_RE.match(lowered)
    if match is None:
        raise ValueError(f"malformed version: {text!r}")
    epoch = int(match.group("epoch") or 0)
    release = tuple(int(part) for part in match.group("release").split("."))
    pre_text = match.group("pre")
    pre = None
    if pre_text is not None:
        pre_match = _PRE_RE.match(pre_text)
        assert pre_match is not None
        pre = (pre_match.group(1), int(pre_match.group(2)))
    post = _segment(lowered, "post")
    dev = _segment(lowered, "dev")
    return Version(raw, epoch, release, pre, post, dev)


def _segment(text: str, name: str) -> int | None:
    match = re.search(r"\." + name + r"([0-9]+)", text)
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class Constraint:
    """One specifier such as ``>=1.2`` or ``~=1.4.2``."""

    operator: str
    version: Version

    def __str__(self) -> str:
        return f"{self.operator}{self.version.text}"

    def allows(self, candidate: Version) -> bool:
        """Return whether ``candidate`` satisfies this single specifier."""
        op = self.operator
        target = self.version
        if op == "==":
            return candidate == target
        if op == "===":
            return candidate.text.lower() == target.text.lower()
        if op == "!=":
            return candidate != target
        if op == ">=":
            return candidate >= target
        if op == "<=":
            return candidate <= target
        if op == ">":
            return candidate > target
        if op == "<":
            return candidate < target
        if op == "~=":
            if len(target.release) < 2:
                raise ValueError("~= requires at least two release components")
            if candidate < target:
                return False
            prefix = target.release[:-1]
            return candidate.epoch == target.epoch and candidate.release[: len(prefix)] == prefix
        raise ValueError(f"unknown operator: {op}")


def parse_specifier(text: object) -> tuple[Constraint, ...]:
    """Parse a comma-separated specifier set, e.g. ``">=1.0,<2"``.

    An empty or whitespace-only string means "any version" and returns ``()``.
    """
    if not isinstance(text, str):
        raise ValueError(f"specifier must be a string, got {type(text).__name__}")
    if not text.strip():
        return ()
    constraints: list[Constraint] = []
    for part in text.split(","):
        match = _SPEC_RE.match(part)
        if match is None:
            raise ValueError(f"malformed specifier: {part.strip()!r}")
        op, version_text = match.group(1), match.group(2)
        version = parse_version(version_text)
        if op == "~=" and len(version.release) < 2:
            raise ValueError(f"~= requires at least two release components: {version_text!r}")
        constraints.append(Constraint(op, version))
    return tuple(constraints)


def satisfies(candidate: Version, specifiers: Sequence[Constraint]) -> bool:
    """Return whether ``candidate`` satisfies every constraint in ``specifiers``."""
    return all(c.allows(candidate) for c in specifiers)


class ResolutionError(Exception):
    """Raised when no assignment satisfies every constraint; ``explanation`` says why."""

    def __init__(self, explanation: str) -> None:
        super().__init__(explanation)
        self.explanation = explanation


@dataclass
class _State:
    """Mutable search state: chosen versions plus every constraint seen so far."""

    chosen: dict[str, Version] = field(default_factory=dict)
    # name -> list of (Constraint, source label) so conflicts can name their origin.
    constraints: dict[str, list[tuple[Constraint, str]]] = field(default_factory=dict)
    last_failure: str = ""


def _versions_for(index: Mapping[str, Mapping[str, Mapping[str, str]]], name: str) -> list[Version]:
    """Return the parsed versions of ``name`` sorted ascending; rejects malformed index entries."""
    releases = index[name]
    parsed = []
    for text in releases:
        try:
            parsed.append(parse_version(text))
        except ValueError as exc:
            raise ValueError(f"index entry {name}=={text!r} is malformed: {exc}") from None
    return sorted(parsed)


def _explain(state: _State, name: str) -> str:
    """Describe the constraints on ``name`` that no candidate could satisfy."""
    parts = [f"{src} requires {name}{c}" for c, src in state.constraints.get(name, [])]
    return f"no version of {name} satisfies " + ("; ".join(parts) if parts else "the constraints")


def _search(
    state: _State,
    index: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> bool:
    """Depth-first search: pick the first unresolved package in name order, try highest first."""
    pending = sorted(n for n in state.constraints if n not in state.chosen)
    if not pending:
        return True
    name = pending[0]
    if name not in index:
        state.last_failure = f"unknown package {name}"
        return False
    specs = [c for c, _ in state.constraints[name]]
    candidates = [v for v in reversed(_versions_for(index, name)) if satisfies(v, specs)]
    if not candidates:
        state.last_failure = _explain(state, name)
        return False
    for version in candidates:
        deps = index[name][version.text]
        # Snapshot so a failed branch leaves no trace behind (backtracking).
        saved_constraints = {k: list(v) for k, v in state.constraints.items()}
        state.chosen[name] = version
        ok = True
        for dep, spec_text in sorted(deps.items()):
            source = f"{name}=={version.text}"
            try:
                new_specs = parse_specifier(spec_text)
            except ValueError as exc:
                raise ValueError(f"index entry {source} has bad specifier for {dep}: {exc}") from None
            state.constraints.setdefault(dep, []).extend((c, source) for c in new_specs)
            if dep in state.chosen and not satisfies(state.chosen[dep], new_specs):
                state.last_failure = (
                    f"{source} requires {dep}{spec_text}, but {dep}=={state.chosen[dep]} is selected"
                )
                ok = False
                break
        if ok and _search(state, index):
            return True
        del state.chosen[name]
        state.constraints = saved_constraints
    return False


def resolve(
    root: Mapping[str, str],
    index: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> dict[str, Version]:
    """Resolve ``root`` requirements against ``index``.

    ``root`` maps package name to a specifier string (``""`` means any version).
    ``index`` maps package name to ``{version_text: {dependency: specifier_text}}``.
    Returns ``{name: Version}`` sorted by name, choosing the highest compatible
    version of each package. Raises ``ResolutionError`` with an explanation when
    no assignment exists, and ``ValueError`` for malformed input.
    """
    if not isinstance(root, Mapping) or not isinstance(index, Mapping):
        raise ValueError("root and index must be mappings")
    state = _State()
    for name, spec_text in sorted(root.items()):
        if not isinstance(name, str) or not name:
            raise ValueError("package names must be non-empty strings")
        specs = parse_specifier(spec_text)
        state.constraints.setdefault(name, []).extend((c, "root") for c in specs)
    if not state.constraints:
        return {}
    if not _search(state, index):
        raise ResolutionError(state.last_failure or "no assignment satisfies the constraints")
    return dict(sorted(state.chosen.items()))
