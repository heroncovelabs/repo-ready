"""Deterministic diffs of dependency lock files.

Two lock formats are supported:

* pip-style ``requirements`` locks, where each pinned dependency is written as
  ``name==version`` (optionally with extras, ``--hash`` options, environment
  markers and ``\\`` line continuations);
* npm ``package-lock.json`` documents, using the ``packages`` map of lockfile
  versions 2/3 or, when that is absent, the nested ``dependencies`` tree of
  lockfile version 1.

Each diff returns one :class:`PackageChange` per package whose pinned version
differs, sorted by package name.  Changes are classified as ``added``,
``removed``, ``major``, ``minor`` or ``patch``.  Malformed entries are skipped
rather than raising, and only version-like strings are ever reported, so URLs,
credentials and ``resolved`` metadata embedded in a lock never reach the output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ChangeKind = Literal["added", "removed", "major", "minor", "patch"]

_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?:\[[^\]]*\])?"
    r"\s*===?\s*(?P<version>[^\s;,\\]+)"
)
_SAFE_VERSION_RE = re.compile(r"^v?[0-9][0-9A-Za-z.!+_-]*$")
_RELEASE_RE = re.compile(r"^(?:(?P<epoch>\d+)!)?v?(?P<release>\d+(?:\.\d+)*)")
_NAME_SEPARATOR_RE = re.compile(r"[-_.]+")
_NODE_MODULES = "node_modules/"


@dataclass(frozen=True)
class PackageChange:
    """A single dependency whose locked version changed.

    ``before`` is ``None`` for added packages and ``after`` is ``None`` for
    removed ones.  For version changes, ``kind`` names the most significant
    component of the release that differs (downgrades are classified the same
    way as upgrades).
    """

    name: str
    kind: ChangeKind
    before: str | None
    after: str | None


def diff_requirements_locks(before_text: str, after_text: str) -> list[PackageChange]:
    """Diff two pip ``requirements`` lock texts.

    Package names are normalised per PEP 503 (lower-case, runs of ``-``, ``_``
    and ``.`` collapsed to ``-``).  Only exact pins (``==`` or ``===``) are
    considered; comments, options, unpinned and URL requirements are ignored.
    When a package is pinned more than once, the last pin wins.
    """
    return _diff(_parse_requirements(before_text), _parse_requirements(after_text))


def diff_package_locks(
    before_json: Mapping[str, object], after_json: Mapping[str, object]
) -> list[PackageChange]:
    """Diff two parsed npm ``package-lock.json`` documents.

    Packages are named by their install path with the leading
    ``node_modules/`` removed, so a nested copy appears as
    ``parent/node_modules/child``.  The root project, workspace links and
    entries without a version-like ``version`` string are ignored, as is any
    input that is not a mapping.
    """
    return _diff(_parse_package_lock(before_json), _parse_package_lock(after_json))


def _diff(before: Mapping[str, str], after: Mapping[str, str]) -> list[PackageChange]:
    changes: list[PackageChange] = []
    for name in sorted(before.keys() | after.keys()):
        old = before.get(name)
        new = after.get(name)
        if old == new:
            continue
        if old is None:
            changes.append(PackageChange(name, "added", None, new))
        elif new is None:
            changes.append(PackageChange(name, "removed", old, None))
        else:
            changes.append(PackageChange(name, _classify(old, new), old, new))
    return changes


def _classify(before: str, after: str) -> ChangeKind:
    """Classify a change between two differing version strings.

    Versions without a numeric release (or with a differing epoch) are
    treated conservatively as ``major``.  Versions sharing the same release
    but differing in pre-release, local or build suffixes count as ``patch``.
    """
    old = _release(before)
    new = _release(after)
    if old is None or new is None or old[0] != new[0]:
        return "major"
    old_parts, new_parts = old[1], new[1]
    width = max(len(old_parts), len(new_parts), 3)
    old_parts += (0,) * (width - len(old_parts))
    new_parts += (0,) * (width - len(new_parts))
    if old_parts[0] != new_parts[0]:
        return "major"
    if old_parts[1] != new_parts[1]:
        return "minor"
    return "patch"


def _release(version: str) -> tuple[int, tuple[int, ...]] | None:
    match = _RELEASE_RE.match(version)
    if match is None:
        return None
    epoch = int(match.group("epoch") or 0)
    return epoch, tuple(int(part) for part in match.group("release").split("."))


def _is_safe_version(value: object) -> bool:
    return isinstance(value, str) and _SAFE_VERSION_RE.match(value) is not None


def _normalize_python_name(name: str) -> str:
    return _NAME_SEPARATOR_RE.sub("-", name).lower()


def _parse_requirements(text: str) -> dict[str, str]:
    pins: dict[str, str] = {}
    if not isinstance(text, str):
        return pins
    for line in text.replace("\\\r\n", " ").replace("\\\n", " ").splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith(("#", "-")):
            continue
        match = _REQUIREMENT_RE.match(line)
        if match is None or not _is_safe_version(match.group("version")):
            continue
        pins[_normalize_python_name(match.group("name"))] = match.group("version")
    return pins


def _parse_package_lock(document: object) -> dict[str, str]:
    pins: dict[str, str] = {}
    if not isinstance(document, Mapping):
        return pins
    packages = document.get("packages")
    if isinstance(packages, Mapping):
        for path, entry in packages.items():
            if not isinstance(path, str) or not path.startswith(_NODE_MODULES):
                continue
            if not isinstance(entry, Mapping) or entry.get("link"):
                continue
            version = entry.get("version")
            if _is_safe_version(version):
                pins[path[len(_NODE_MODULES):]] = version
        return pins
    _collect_v1_dependencies(document.get("dependencies"), "", pins)
    return pins


def _collect_v1_dependencies(tree: object, prefix: str, pins: dict[str, str]) -> None:
    if not isinstance(tree, Mapping):
        return
    for name, entry in tree.items():
        if not isinstance(name, str) or not name or not isinstance(entry, Mapping):
            continue
        path = prefix + name
        version = entry.get("version")
        if _is_safe_version(version):
            pins[path] = version
        _collect_v1_dependencies(entry.get("dependencies"), path + "/" + _NODE_MODULES, pins)
