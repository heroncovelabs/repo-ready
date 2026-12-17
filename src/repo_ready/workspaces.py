"""Deterministic, root-only discovery of monorepo workspace members.

Members are declared by root workspace manifests: ``pnpm-workspace.yaml``
``packages``, ``package.json`` ``workspaces`` (a list or ``{"packages": [...]}``),
``Cargo.toml`` ``[workspace]``, ``go.work`` ``use`` directives and
``pyproject.toml`` ``[tool.uv.workspace]``.  Member patterns are expanded strictly
inside the repository: absolute patterns, ``..`` segments and symlinks resolving
outside the root are ignored, as are malformed manifests.  A matched directory
is a member only when it contains its ecosystem's manifest.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

PNPM_WORKSPACE = "pnpm-workspace.yaml"
PACKAGE_JSON = "package.json"
CARGO_TOML = "Cargo.toml"
GO_WORK = "go.work"
GO_MOD = "go.mod"
PYPROJECT = "pyproject.toml"

_MEMBER_MANIFESTS = {
    "go": GO_MOD,
    "node": PACKAGE_JSON,
    "python": PYPROJECT,
    "rust": CARGO_TOML,
}

_GLOB_MAGIC = re.compile(r"[*?[]")
_YAML_COMMENT = re.compile(r"(?:^|\s)#.*$")
_GO_USE_BLOCK = re.compile(r"use\s*\(")
_GO_USE_LINE = re.compile(r"use\s+(\S.*)")
_GO_MODULE = re.compile(r"^\s*module\s+(\S+)", re.MULTILINE)

Patterns = tuple[list[str], list[str]]


@dataclass(frozen=True)
class WorkspaceMember:
    """A workspace member directory and the manifest that identifies it."""

    ecosystem: str
    name: str
    root_relpath: str
    manifest_relpath: str


def discover_workspaces(repo_root: Path) -> list[WorkspaceMember]:
    """Return workspace members declared under ``repo_root``.

    Results are deduplicated per ``(ecosystem, root_relpath)`` and sorted by
    that key. ``root_relpath`` is the POSIX path of the resolved member
    directory relative to the repository (``"."`` for the root itself).
    """
    root = Path(repo_root).resolve()
    sources: tuple[tuple[str, Patterns], ...] = (
        ("node", _pnpm_patterns(root)),
        ("node", _package_json_patterns(root)),
        ("rust", _cargo_patterns(root)),
        ("go", _go_work_patterns(root)),
        ("python", _uv_patterns(root)),
    )
    members: dict[tuple[str, str], WorkspaceMember] = {}
    for ecosystem, (include, exclude) in sources:
        for relpath in _expand(root, include) - _expand(root, exclude):
            key = (ecosystem, relpath)
            if key not in members:
                member = _member(root, ecosystem, relpath)
                if member:
                    members[key] = member
    return [members[key] for key in sorted(members)]


def _pnpm_patterns(root: Path) -> Patterns:
    text = _read(root, PNPM_WORKSPACE)
    return _split_negations(_yaml_packages(text)) if text is not None else ([], [])


def _package_json_patterns(root: Path) -> Patterns:
    workspaces = _table(_load_json(_read(root, PACKAGE_JSON))).get("workspaces")
    if isinstance(workspaces, dict):
        workspaces = workspaces.get("packages")
    return _split_negations(_strings(workspaces))


def _cargo_patterns(root: Path) -> Patterns:
    workspace = _table(_load_toml(_read(root, CARGO_TOML)), "workspace")
    return _strings(workspace.get("members")), _strings(workspace.get("exclude"))


def _uv_patterns(root: Path) -> Patterns:
    workspace = _table(_load_toml(_read(root, PYPROJECT)), "tool", "uv", "workspace")
    return _strings(workspace.get("members")), _strings(workspace.get("exclude"))


def _go_work_patterns(root: Path) -> Patterns:
    text = _read(root, GO_WORK)
    if text is None:
        return [], []
    paths: list[str] = []
    in_block = False
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].strip()
        if in_block:
            if line == ")":
                in_block = False
            elif line:
                paths.append(_unquote(line))
        elif _GO_USE_BLOCK.fullmatch(line):
            in_block = True
        elif match := _GO_USE_LINE.fullmatch(line):
            paths.append(_unquote(match.group(1)))
    return paths, []


def _yaml_packages(text: str) -> list[str]:
    """Return the ``packages`` sequence of a pnpm workspace file.

    Only the subset used by ``pnpm-workspace.yaml`` is understood: a top-level
    ``packages`` key holding a block sequence or a flow sequence of scalars.
    """
    patterns: list[str] = []
    in_packages = False
    for raw in text.splitlines():
        line = _YAML_COMMENT.sub("", raw).rstrip()
        if not line.strip():
            continue
        item = line.lstrip()
        if not line[0].isspace() and not item.startswith("-"):
            key, _, value = line.partition(":")
            in_packages = key.strip() == "packages"
            value = value.strip()
            if in_packages and value.startswith("[") and value.endswith("]"):
                patterns.extend(_unquote(part) for part in value[1:-1].split(","))
                in_packages = False
        elif in_packages and item.startswith("-"):
            patterns.append(_unquote(item[1:]))
    return [pattern for pattern in patterns if pattern]


def _expand(root: Path, patterns: Iterable[str]) -> set[str]:
    """Return relpaths of directories inside ``root`` matched by ``patterns``."""
    found: set[str] = set()
    for pattern in patterns:
        safe = _safe_pattern(pattern)
        if safe is None:
            continue
        candidates = root.glob(safe) if _GLOB_MAGIC.search(safe) else [root / safe]
        for candidate in candidates:
            relpath = _inside(root, candidate)
            if relpath is not None and candidate.is_dir():
                found.add(relpath)
    return found


def _safe_pattern(pattern: str) -> str | None:
    """Normalize ``pattern`` or return ``None`` if it may escape the repository."""
    text = pattern.strip().replace("\\", "/")
    if not text or text.startswith("/") or PureWindowsPath(text).is_absolute():
        return None
    posix = PurePosixPath(text)
    if ".." in posix.parts:
        return None
    return posix.as_posix()


def _inside(root: Path, path: Path) -> str | None:
    """Return the resolved POSIX relpath of ``path`` or ``None`` if outside ``root``."""
    try:
        return path.resolve().relative_to(root).as_posix()
    except (OSError, RuntimeError, ValueError):
        return None


def _member(root: Path, ecosystem: str, relpath: str) -> WorkspaceMember | None:
    manifest = PurePosixPath(relpath, _MEMBER_MANIFESTS[ecosystem]).as_posix()
    text = _read(root, manifest)
    if text is None:
        return None
    name = _member_name(ecosystem, text) or PurePosixPath(relpath).name or root.name
    return WorkspaceMember(ecosystem, name, relpath, manifest)


def _member_name(ecosystem: str, text: str) -> str | None:
    if ecosystem == "go":
        match = _GO_MODULE.search(text)
        return _unquote(match.group(1)) if match else None
    if ecosystem == "node":
        name = _table(_load_json(text)).get("name")
    elif ecosystem == "rust":
        name = _table(_load_toml(text), "package").get("name")
    else:
        name = _table(_load_toml(text), "project").get("name")
    return name if isinstance(name, str) else None


def _read(root: Path, relpath: str) -> str | None:
    """Read a regular file inside ``root``; ``None`` if missing, unsafe or unreadable."""
    path = root / relpath
    if _inside(root, path) is None or not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _load_json(text: str | None) -> Any:
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _load_toml(text: str | None) -> Any:
    if text is None:
        return None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None


def _table(data: Any, *keys: str) -> dict[str, Any]:
    """Return the nested table at ``keys`` or ``{}`` if any level is not a table."""
    for key in keys:
        data = data.get(key) if isinstance(data, dict) else None
    return data if isinstance(data, dict) else {}


def _strings(value: Any) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _split_negations(patterns: list[str]) -> Patterns:
    include = [p for p in patterns if not p.startswith("!")]
    exclude = [p[1:] for p in patterns if p.startswith("!")]
    return include, exclude


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value
