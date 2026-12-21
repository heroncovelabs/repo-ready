"""Static import-graph reachability check for dead module candidates.

Pure standard library.  Nothing is imported or executed: sources are parsed
with :mod:`ast` and a module graph is built from ``import`` statements,
``from`` imports (including relative ones) and string-literal calls to
``importlib.import_module`` / ``__import__``.

Roots (always considered referenced):

- modules named in ``entrypoints`` (exact names or ``fnmatch`` patterns);
- modules matching the ``allowlist`` (module-name or path ``fnmatch`` patterns);
- ``__main__`` modules;
- modules that cannot be parsed (conservative).

A non-test module that no root reaches is a *dead module candidate*.  A test
file that is not allowlisted and imports no reachable internal module is an
*orphaned test candidate*.  Results are sorted, so output is deterministic.
Candidates are hints for a human to review in the public repo or private repo,
not proof of dead code.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath

__all__ = [
    "DeadModuleReport",
    "find_dead_module_candidates",
    "scan_directory",
    "main",
]

_SKIP_DIRS = frozenset(
    {".git", ".hg", ".venv", "venv", "node_modules", "__pycache__", ".tox", "build", "dist"}
)


@dataclass(frozen=True)
class DeadModuleReport:
    """Result of a reachability analysis."""

    dead_modules: tuple[str, ...] = ()
    orphaned_tests: tuple[str, ...] = ()
    reachable_modules: tuple[str, ...] = ()
    unparsable: tuple[str, ...] = ()
    edges: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return not self.dead_modules and not self.orphaned_tests

    def to_dict(self) -> dict[str, object]:
        return {
            "dead_modules": list(self.dead_modules),
            "orphaned_tests": list(self.orphaned_tests),
            "reachable_modules": list(self.reachable_modules),
            "unparsable": list(self.unparsable),
            "edges": {k: list(v) for k, v in sorted(self.edges.items())},
        }


def _norm(path: str) -> str:
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _is_test_path(path: str) -> bool:
    pp = PurePosixPath(path)
    name = pp.name
    if name == "conftest.py":
        return True
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return any(part in ("tests", "test") for part in pp.parts[:-1])


def _module_name(path: str, roots: Sequence[str]) -> str | None:
    """Map a ``.py`` path to a dotted module name, or ``None``."""
    if not path.endswith(".py"):
        return None
    best = path
    for root in sorted((_norm(r).strip("/") for r in roots), key=len, reverse=True):
        if root and path.startswith(root + "/"):
            best = path[len(root) + 1 :]
            break
    parts = best[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts or not all(p.isidentifier() for p in parts):
        return None
    return ".".join(parts)


def _matches(patterns: Iterable[str], *names: str) -> bool:
    return any(fnmatch.fnmatchcase(n, p) for p in patterns for n in names)


def _extract_imports(tree: ast.AST, module: str, is_package: bool) -> set[str]:
    """Return candidate absolute dotted names referenced by ``tree``."""
    found: set[str] = set()
    package = module if is_package else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".") if package else []
                up = node.level - 1
                if up > len(parts):
                    continue
                base_parts = parts[: len(parts) - up]
                base = ".".join(base_parts + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            if base:
                found.add(base)
            for alias in node.names:
                if alias.name == "*":
                    continue
                found.add(base + "." + alias.name if base else alias.name)
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if (
                name in ("import_module", "__import__")
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                target = node.args[0].value
                if not target.startswith("."):
                    found.add(target)
    return found


def _resolve(name: str, known: frozenset[str]) -> set[str]:
    """Known modules touched by importing ``name`` (itself plus ancestors)."""
    out: set[str] = set()
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        cand = ".".join(parts[:i])
        if cand in known:
            out.add(cand)
    return out


def find_dead_module_candidates(
    files: Mapping[str, str],
    entrypoints: Iterable[str] = (),
    allowlist: Iterable[str] = (),
    source_roots: Sequence[str] = ("src",),
) -> DeadModuleReport:
    """Analyse ``files`` (relative posix path -> source text)."""
    entry = tuple(entrypoints)
    allow = tuple(allowlist)
    source = {_norm(p): t for p, t in files.items()}
    paths = sorted(source)

    mods: dict[str, str] = {}
    tests: dict[str, str] = {}
    for path in paths:
        if not path.endswith(".py"):
            continue
        if _is_test_path(path):
            tests[path] = _module_name(path, source_roots) or ""
            continue
        name = _module_name(path, source_roots)
        if name is not None:
            mods.setdefault(name, path)
    known = frozenset(mods)

    unparsable: set[str] = set()

    def analyse(path: str, name: str, specific: bool = False) -> set[str]:
        try:
            tree = ast.parse(source[path], filename=path)
        except (SyntaxError, ValueError):
            unparsable.add(path)
            return set()
        is_pkg = PurePosixPath(path).name == "__init__.py"
        targets: set[str] = set()
        for raw in _extract_imports(tree, name, is_pkg):
            hit = _resolve(raw, known)
            if specific and hit:
                hit = {max(hit, key=len)}
            targets |= hit
        targets.discard(name)
        return targets

    edges = {name: analyse(path, name) for name, path in sorted(mods.items())}
    test_edges = {path: analyse(path, name, True) for path, name in sorted(tests.items())}

    roots = {
        name
        for name, path in mods.items()
        if name == "__main__"
        or name.endswith(".__main__")
        or _matches(entry, name, path)
        or _matches(allow, name, path)
        or path in unparsable
    }
    reachable: set[str] = set()
    stack = sorted(roots)
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        stack.extend(sorted(edges.get(cur, set()) - reachable))

    dead = sorted(n for n in mods if n not in reachable)
    orphaned = sorted(
        p
        for p in tests
        if PurePosixPath(p).name != "conftest.py"
        and not _matches(allow, p, tests[p])
        and p not in unparsable
        and not (test_edges[p] & reachable)
    )
    return DeadModuleReport(
        dead_modules=tuple(dead),
        orphaned_tests=tuple(orphaned),
        reachable_modules=tuple(sorted(reachable)),
        unparsable=tuple(sorted(unparsable)),
        edges={k: tuple(sorted(v)) for k, v in sorted(edges.items())},
    )


def scan_directory(
    root: str,
    entrypoints: Iterable[str] = (),
    allowlist: Iterable[str] = (),
    source_roots: Sequence[str] = ("src",),
) -> DeadModuleReport:
    """Read ``*.py`` files under ``root`` and analyse them."""
    files: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                try:
                    with open(full, encoding="utf-8") as fh:
                        files[rel] = fh.read()
                except (OSError, UnicodeDecodeError):
                    files[rel] = "def (:\n"  # forces the unparsable path
    return find_dead_module_candidates(files, entrypoints, allowlist, source_roots)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find dead module candidates.")
    parser.add_argument("path", nargs="?", default=".")
    parser.add_argument("--entrypoint", action="append", default=[])
    parser.add_argument("--allow", action="append", default=[])
    parser.add_argument("--source-root", action="append", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = scan_directory(
        args.path, args.entrypoint, args.allow, tuple(args.source_root or ("src",))
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        for m in report.dead_modules:
            print(f"dead-module: {m}")
        for t in report.orphaned_tests:
            print(f"orphaned-test: {t}")
        for u in report.unparsable:
            print(f"unparsable: {u}")
    return 0 if report.clean else 1


if __name__ == "__main__":
    sys.exit(main())
