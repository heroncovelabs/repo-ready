"""Deterministic PEP 440-style version parsing, constraint evaluation and resolution.

Pure standard library. Public surface:

- ``parse_version(text)`` -> ``Version``; raises ``ValueError`` for malformed input.
- ``Version`` supports total ordering (PEP 440 release/pre/post/dev ordering,
  trailing zeros in the release segment are insignificant).
- ``parse_specifier(text)`` -> ``Specifier`` for one clause using one of
  ``==``, ``!=``, ``>=``, ``<=``, ``>``, ``<``, ``~=`` (``===`` is accepted as an
  exact string match). ``parse_constraint(text)`` parses a comma-separated set.
- ``resolve(root, index)`` performs backtracking resolution over a package graph.
  ``index`` maps a package name to a mapping ``{version_text: {dep_name: spec_text}}``.
  ``root`` maps a package name to a constraint string. Candidates are tried from
  highest to lowest version, so the result is the highest-compatible selection.
  Unsatisfiable graphs raise ``ResolutionError`` whose message explains the conflict.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

__all__ = [
    "Version",
    "Specifier",
    "ResolutionError",
    "parse_version",
    "parse_specifier",
    "parse_constraint",
    "satisfies",
    "resolve",
    "normalize_name",
]

_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>[0-9]+)!)?
    (?P<release>[0-9]+(?:\.[0-9]+)*)
    (?P<pre>[-_.]?(?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_n>[0-9]+)?)?
    (?P<post>(?:-(?P<post_n1>[0-9]+))|(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?))?
    (?P<dev>[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PRE_ORDER = {"a": "a", "alpha": "a", "b": "b", "beta": "b", "c": "rc", "rc": "rc", "pre": "rc", "preview": "rc"}

_SPEC_RE = re.compile(r"^\s*(===|==|!=|>=|<=|~=|>|<)\s*(\S+?)\s*$")


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized project name (lowercase, runs of ``-_.`` as ``-``)."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("package name must be a non-empty string")
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


class ResolutionError(Exception):
    """Raised when no assignment of versions satisfies every constraint."""


@dataclass(frozen=True)
class Version:
    """A parsed PEP 440 version. ``pre`` is ``(letter, number)`` or ``None``."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None
    post: int | None
    dev: int | None
    local: str | None
    text: str

    def _trimmed_release(self) -> tuple[int, ...]:
        # Trailing zeros are insignificant: 1.0 == 1.0.0.
        parts = list(self.release)
        while len(parts) > 1 and parts[-1] == 0:
            parts.pop()
        return tuple(parts)

    def _key(self) -> tuple:
        release = self._trimmed_release()
        # A dev release sorts before the pre-release it belongs to; a bare final
        # release sorts after all its pre-releases.
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key: tuple = (-1, 0)
        elif self.pre is None:
            pre_key = (1, 0)
        else:
            pre_key = (0, ("abrc".index(self.pre[0][0]) if self.pre[0] != "rc" else 2, self.pre[1]))
        post_key = (-1, 0) if self.post is None else (0, self.post)
        dev_key = (1, 0) if self.dev is None else (0, self.dev)
        local_key = () if self.local is None else tuple(
            (0, int(p), "") if p.isdigit() else (-1, 0, p) for p in re.split(r"[-_.]", self.local.lower())
        )
        return (self.epoch, release, pre_key, post_key, dev_key, local_key)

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

    def without_local(self) -> "Version":
        return Version(self.epoch, self.release, self.pre, self.post, self.dev, None, self.text)


def parse_version(text: object) -> Version:
    """Parse a PEP 440-style version string, raising ``ValueError`` when malformed."""
    if not isinstance(text, str):
        raise ValueError("version must be a string")
    if not text.strip():
        raise ValueError("version must not be empty")
    match = _VERSION_RE.match(text)
    if match is None:
        raise ValueError(f"malformed version: {text!r}")
    pre = None
    if match.group("pre_l"):
        pre = (_PRE_ORDER[match.group("pre_l").lower()], int(match.group("pre_n") or 0))
    post = None
    if match.group("post_n1") is not None:
        post = int(match.group("post_n1"))
    elif match.group("post") is not None:
        post = int(match.group("post_n2") or 0)
    dev = None
    if match.group("dev_l"):
        dev = int(match.group("dev_n") or 0)
    return Version(
        epoch=int(match.group("epoch") or 0),
        release=tuple(int(p) for p in match.group("release").split(".")),
        pre=pre,
        post=post,
        dev=dev,
        local=match.group("local"),
        text=text.strip(),
    )


@dataclass(frozen=True)
class Specifier:
    """One version clause such as ``>=1.2`` or ``~=1.4.2``."""

    operator: str
    version_text: str

    def __str__(self) -> str:
        return f"{self.operator}{self.version_text}"

    def contains(self, version: Version) -> bool:
        """Return whether ``version`` satisfies this clause."""
        return satisfies(version, self)


def parse_specifier(text: object) -> Specifier:
    """Parse one clause; raises ``ValueError`` for unknown operators or bad versions."""
    if not isinstance(text, str):
        raise ValueError("specifier must be a string")
    match = _SPEC_RE.match(text)
    if match is None:
        raise ValueError(f"malformed specifier: {text!r}")
    operator, raw = match.groups()
    if operator == "===":
        return Specifier(operator, raw)
    if raw.endswith(".*"):
        if operator not in ("==", "!="):
            raise ValueError("wildcard is only allowed with == and !=")
        parse_version(raw[:-2])
        return Specifier(operator, raw)
    version = parse_version(raw)
    if operator == "~=":
        if len(version.release) < 2:
            raise ValueError("~= requires at least two release segments")
        if version.post is None and version.dev is None and version.local is not None:
            raise ValueError("~= does not accept local version labels")
    return Specifier(operator, raw)


def parse_constraint(text: object) -> tuple[Specifier, ...]:
    """Parse a comma-separated constraint set; empty input means 'any version'."""
    if not isinstance(text, str):
        raise ValueError("constraint must be a string")
    if not text.strip():
        return ()
    return tuple(parse_specifier(part) for part in text.split(","))


def _release_prefix(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release[:length] + (0,) * max(0, length - len(release))


def satisfies(version: Version, spec: Specifier) -> bool:
    """Return whether ``version`` satisfies ``spec`` under PEP 440 rules."""
    op = spec.operator
    if op == "===":
        return version.text.lower() == spec.version_text.lower()
    if op in ("==", "!=") and spec.version_text.endswith(".*"):
        # Prefix match: 4.* matches any release whose leading segments equal 4.
        prefix_version = parse_version(spec.version_text[:-2])
        prefix = prefix_version.release
        equal = version.release[: len(prefix)] == prefix and version.epoch == prefix_version.epoch
        return equal if op == "==" else not equal
    target = parse_version(spec.version_text)
    if op in ("==", "!="):
        # A specifier without a local label ignores the candidate's label.
        candidate = version if target.local is not None else version.without_local()
        equal = candidate == target
        return equal if op == "==" else not equal
    if op == ">=":
        return version >= target
    if op == "<=":
        return version <= target
    if op == ">":
        # PEP 440: >V excludes post-releases of V itself and any local label of V.
        if version <= target:
            return False
        return not (version.release == target.release and version.pre == target.pre
                    and version.post == target.post and version.epoch == target.epoch
                    and version.dev == target.dev and version.local is not None)
    if op == "<":
        return version < target
    if op == "~=":
        if version < target:
            return False
        prefix = target.release[:-1]
        return _release_prefix(version.release, len(prefix)) == prefix
    raise ValueError(f"unknown operator: {op}")




def _candidate_key(version_text: str) -> Version:
    return parse_version(version_text)


def resolve(
    root: Mapping[str, str],
    index: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> dict[str, str]:
    """Pick one version per package so every constraint holds; highest versions first.

    ``root`` maps package name -> constraint text (``""`` means any version).
    ``index`` maps package name -> {version_text: {dep_name: constraint_text}}.
    Returns ``{name: version_text}`` for every reachable package, sorted by name.
    Raises ``ResolutionError`` with an explanation when the graph is unsatisfiable.
    """
    names = [normalize_name(n) for n in root]
    if len(set(names)) != len(names):
        raise ValueError("duplicate package names in root constraints")
    norm_index: dict[str, dict[str, dict[str, str]]] = {}
    for name, versions in index.items():
        norm_index[normalize_name(name)] = {
            str(v): {normalize_name(d): c for d, c in deps.items()} for v, deps in versions.items()
        }
    root_norm = {normalize_name(n): c for n, c in root.items()}
    for name, text in root_norm.items():
        parse_constraint(text)

    # Backtracking: each step picks the alphabetically first unresolved package,
    # tries its matching versions highest first, and recurses. A dead end returns
    # None so the caller tries the next candidate instead of failing outright.
    reasons: list[str] = []

    def explain(name: str, constraints: list[tuple[str, str]]) -> str:
        return "; ".join(f"{src} requires {name} {c or 'any version'}" for src, c in constraints)

    def search(chosen: dict[str, str], requirements: dict[str, list[tuple[str, str]]]) -> dict[str, str] | None:
        pending = sorted(n for n in requirements if n not in chosen)
        if not pending:
            return dict(sorted(chosen.items()))
        name = pending[0]
        clauses = requirements[name]
        if name not in norm_index:
            reasons.append(f"unknown package {name}: {explain(name, clauses)}")
            return None
        matching = [
            text
            for text in norm_index[name]
            if all(_satisfies_text(parse_version(text), c) for _, c in clauses)
        ]
        matching.sort(key=_candidate_key, reverse=True)
        if not matching:
            reasons.append(f"no version of {name} satisfies: {explain(name, clauses)}")
            return None
        for text in matching:
            deps = norm_index[name][text]
            next_chosen = dict(chosen)
            next_chosen[name] = text
            next_reqs = {k: list(v) for k, v in requirements.items()}
            conflict = False
            for dep, dep_text in deps.items():
                next_reqs.setdefault(dep, []).append((f"{name}=={text}", dep_text))
                if dep in next_chosen and not _satisfies_text(parse_version(next_chosen[dep]), dep_text):
                    reasons.append(
                        f"{name}=={text} requires {dep} {dep_text}, but {dep}=={next_chosen[dep]} is selected"
                    )
                    conflict = True
                    break
            if conflict:
                continue
            result = search(next_chosen, next_reqs)
            if result is not None:
                return result
        return None

    initial = {n: [("root", c)] for n, c in root_norm.items()}
    result = search({}, initial)
    if result is None:
        detail = "; ".join(dict.fromkeys(reasons)) or "no consistent selection"
        raise ResolutionError(f"unsatisfiable constraints: {detail}")
    return result


def _satisfies_text(version: Version, constraint_text: str) -> bool:
    if not constraint_text.strip():
        return True
    return all(satisfies(version, clause) for clause in parse_constraint(constraint_text))
