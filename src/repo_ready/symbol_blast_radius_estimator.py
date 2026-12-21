"""Estimate the blast radius of changing Python files in a public repo or private repo.

Given in-memory sources (repository-relative path -> source text) and a set of
target paths, :func:`estimate_blast_radius` parses every file with :mod:`ast`,
builds an import graph and returns the downstream modules and test files that
transitively import a target, plus the call sites that use a target's symbols.

Targets must be relative POSIX-style paths of files present in ``sources``;
anything else raises ``ValueError``.  Files with syntax errors are reported in
``unparsable`` and contribute no edges.  All results are sorted, so they never
depend on input order.  Pure standard library, no file system access.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = ["BlastRadius", "CallSite", "estimate_blast_radius", "module_name"]


@dataclass(frozen=True, order=True)
class CallSite:
    """A call in ``path`` at ``line`` to ``symbol`` defined in ``module``."""

    path: str
    line: int
    module: str
    symbol: str


@dataclass(frozen=True)
class BlastRadius:
    """Result of an estimate."""

    targets: tuple[str, ...]
    affected_modules: tuple[str, ...]
    affected_tests: tuple[str, ...]
    call_sites: tuple[CallSite, ...]
    unparsable: tuple[str, ...]


def _normalize(path: object) -> str:
    if not isinstance(path, str):
        raise ValueError(f"path must be a string, got {type(path).__name__}")
    raw = path.replace("\\", "/")
    if not raw.strip():
        raise ValueError("path must not be empty")
    if raw.startswith("/") or (len(raw) > 1 and raw[1] == ":"):
        raise ValueError(f"path must be relative: {path!r}")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"invalid path: {path!r}")
    return "/".join(parts)


def module_name(path: str) -> str:
    """Return the dotted module name for a ``.py`` path (a leading ``src/`` is dropped)."""
    parts = _normalize(path).split("/")
    if parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    last = parts[-1]
    if not last.endswith(".py"):
        raise ValueError(f"not a Python file: {path!r}")
    last = last[:-3]
    if last == "__init__":
        parts = parts[:-1]
    else:
        parts[-1] = last
    return ".".join(parts)


def _is_test(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
        or "tests" in parts[:-1]
    )


def _resolve_from(node: ast.ImportFrom, importer: str, is_package: bool) -> str | None:
    if node.level == 0:
        return node.module or ""
    pkg = importer.split(".") if is_package else importer.split(".")[:-1]
    drop = node.level - 1
    if drop > len(pkg):
        return None
    base = pkg[: len(pkg) - drop]
    if node.module:
        base = base + node.module.split(".")
    return ".".join(base)


def _link(edge_set: set[str], path_of: Mapping[str, str], dotted: str) -> None:
    """Add edges to ``dotted`` and every parent package (their ``__init__`` runs)."""
    parts = dotted.split(".") if dotted else []
    for i in range(1, len(parts) + 1):
        known = path_of.get(".".join(parts[:i]))
        if known is not None:
            edge_set.add(known)


def estimate_blast_radius(
    sources: Mapping[str, str], targets: Iterable[str]
) -> BlastRadius:
    """Compute modules and tests downstream of ``targets``."""
    if not isinstance(sources, Mapping):
        raise ValueError("sources must be a mapping of path to source text")
    if isinstance(targets, str):
        raise ValueError("targets must be an iterable of paths, not a string")

    files: dict[str, str] = {}
    for path, text in sources.items():
        norm = _normalize(path)
        if not isinstance(text, str):
            raise ValueError(f"source for {path!r} must be a string")
        if norm.endswith(".py"):
            files[norm] = text
    target_set = {_normalize(t) for t in targets}
    if not target_set:
        raise ValueError("targets must not be empty")
    for t in sorted(target_set):
        if t not in files:
            raise ValueError(f"target is not a known Python file: {t!r}")

    mod_of = {p: module_name(p) for p in files}
    path_of: dict[str, str] = {}
    for p in sorted(files):
        path_of.setdefault(mod_of[p], p)

    # edges[importer_path] = {imported_path}; aliases for call-site detection.
    edges: dict[str, set[str]] = {p: set() for p in files}
    calls: list[CallSite] = []
    unparsable: list[str] = []
    for p in sorted(files):
        try:
            tree = ast.parse(files[p], filename=p)
        except (SyntaxError, ValueError):
            unparsable.append(p)
            continue
        is_pkg = p.split("/")[-1] == "__init__.py"
        name_map: dict[str, tuple[str, str | None]] = {}  # local -> (module, symbol)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    _link(edges[p], path_of, a.name)
                    if a.name in path_of:
                        name_map[a.asname or a.name] = (a.name, None)
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_from(node, mod_of[p], is_pkg)
                if base is None:
                    continue
                _link(edges[p], path_of, base)
                for a in node.names:
                    if a.name == "*":
                        continue
                    sub = f"{base}.{a.name}" if base else a.name
                    local = a.asname or a.name
                    if sub in path_of:
                        _link(edges[p], path_of, sub)
                        name_map[local] = (sub, None)
                    elif base in path_of:
                        name_map[local] = (base, a.name)
        edges[p].discard(p)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            chain: list[str] = []
            cur: ast.expr = node.func
            while isinstance(cur, ast.Attribute):
                chain.append(cur.attr)
                cur = cur.value
            if not isinstance(cur, ast.Name):
                continue
            parts = [cur.id] + chain[::-1]
            if len(parts) == 1:
                mod, sym = name_map.get(parts[0], ("", None))
                if sym is not None:
                    calls.append(CallSite(p, node.lineno, mod, sym))
                continue
            for i in range(len(parts) - 1, 0, -1):
                hit = name_map.get(".".join(parts[:i]))
                if hit is not None and hit[1] is None:
                    calls.append(CallSite(p, node.lineno, hit[0], parts[i]))
                    break

    reverse: dict[str, set[str]] = {p: set() for p in files}
    for src, dsts in edges.items():
        for d in dsts:
            reverse[d].add(src)
    seen: set[str] = set()
    stack = sorted(target_set)
    while stack:
        cur = stack.pop()
        for dep in reverse[cur]:
            if dep not in seen and dep not in target_set:
                seen.add(dep)
                stack.append(dep)

    target_modules = {mod_of[t] for t in target_set}
    return BlastRadius(
        targets=tuple(sorted(target_set)),
        affected_modules=tuple(sorted(p for p in seen if not _is_test(p))),
        affected_tests=tuple(sorted(p for p in seen if _is_test(p))),
        call_sites=tuple(sorted(c for c in calls if c.module in target_modules)),
        unparsable=tuple(unparsable),
    )
