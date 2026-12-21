"""Deterministic static analysis of Python imports with the stdlib ``ast`` module.

Python files are discovered by walking ``repo_root`` without following symlinks,
skipping hidden directories, ``__pycache__``, ``node_modules`` and ``venv``.
Module names are derived from repository-relative paths; a leading ``src/``
component is stripped (``src/pkg/a.py`` is ``pkg.a``) and ``__init__.py`` names
its package.  Files whose path components are not identifiers, that cannot be
read, or that fail to parse are skipped.  Source text never appears in output.

``detect_import_cycles`` reports one :class:`ImportViolation` per strongly
connected component of the internal import graph.  Imports guarded by
``if TYPE_CHECKING:`` and a module importing itself are not part of the graph.

``check_layer_boundaries`` reports every import whose importer matches the first
pattern of a forbidden edge and whose imported module matches the second.
"""

from __future__ import annotations

import ast
import os
import stat
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

IMPORT_CYCLE = "import-cycle"
LAYER_BOUNDARY = "layer-boundary"

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules", "venv"})


@dataclass(frozen=True, order=True)
class ImportViolation:
    """A single import problem located at ``relpath:line``.

    ``rule`` is ``"import-cycle"`` or ``"layer-boundary"``.  ``importer`` and
    ``imported`` are dotted module names; for cycles they are the first edge of
    ``cycle``, which lists the modules of the cycle starting from the smallest
    name (the first module is not repeated at the end).
    """

    relpath: str
    line: int
    rule: str
    importer: str
    imported: str
    message: str
    cycle: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Import:
    importer: str
    imported: str
    internal: bool
    relpath: str
    line: int
    type_checking: bool


@dataclass(frozen=True)
class _Module:
    name: str
    relpath: str
    is_package: bool
    tree: ast.Module


def detect_import_cycles(repo_root: Path) -> list[ImportViolation]:
    """Return one violation per import cycle among modules of ``repo_root``.

    Each violation points at the import statement of the cycle's first edge.
    Results are sorted and identical across runs for the same tree.
    """
    edges: dict[str, dict[str, _Import]] = {}
    for imp in _collect_imports(repo_root):
        if not imp.internal or imp.type_checking or imp.importer == imp.imported:
            continue
        targets = edges.setdefault(imp.importer, {})
        known = targets.get(imp.imported)
        if known is None or (imp.relpath, imp.line) < (known.relpath, known.line):
            targets[imp.imported] = imp

    graph = {node: sorted(targets) for node, targets in edges.items()}
    violations = []
    for component in _strongly_connected_components(graph):
        cycle = _shortest_cycle(graph, component)
        first = edges[cycle[0]][cycle[1]]
        violations.append(
            ImportViolation(
                relpath=first.relpath,
                line=first.line,
                rule=IMPORT_CYCLE,
                importer=cycle[0],
                imported=cycle[1],
                message="import cycle: " + " -> ".join((*cycle, cycle[0])),
                cycle=cycle,
            )
        )
    return sorted(violations)


def check_layer_boundaries(
    repo_root: Path, forbidden_edges: Sequence[tuple[str, str]]
) -> list[ImportViolation]:
    """Return imports that cross a forbidden ``(importer, imported)`` edge.

    Patterns are :func:`fnmatch.fnmatchcase` globs matched against a dotted
    module name or any of its dotted prefixes, so ``"pkg.api"`` covers
    ``pkg.api.views`` and ``"*._*"`` covers every private module such as
    ``pkg._impl.core``.  Imports of external modules are checked by their
    absolute name.  An importer that itself matches the imported pattern is
    exempt, so ``("*", "*._*")`` expresses "public modules never import private
    modules" while private modules may still import each other.

    Raises ``ValueError`` if a forbidden edge is not a pair of non-empty strings.
    """
    rules = _validate_rules(forbidden_edges)
    if not rules:
        return []
    violations: set[ImportViolation] = set()
    for imp in _collect_imports(repo_root):
        for source, target in rules:
            if (
                _matches(imp.importer, source)
                and _matches(imp.imported, target)
                and not _matches(imp.importer, target)
            ):
                violations.add(
                    ImportViolation(
                        relpath=imp.relpath,
                        line=imp.line,
                        rule=LAYER_BOUNDARY,
                        importer=imp.importer,
                        imported=imp.imported,
                        message=(
                            f"{imp.importer} imports {imp.imported}, "
                            f"forbidden by rule {source!r} -> {target!r}"
                        ),
                    )
                )
    return sorted(violations)


def _validate_rules(forbidden_edges: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    rules: list[tuple[str, str]] = []
    for index, edge in enumerate(forbidden_edges):
        if (
            not isinstance(edge, (tuple, list))
            or len(edge) != 2
            or not all(isinstance(part, str) and part.strip() for part in edge)
        ):
            raise ValueError(
                f"forbidden_edges[{index}] must be a pair of non-empty module patterns"
            )
        rules.append((edge[0].strip(), edge[1].strip()))
    return rules


def _matches(module: str, pattern: str) -> bool:
    parts = module.split(".")
    return any(
        fnmatchcase(".".join(parts[:end]), pattern) for end in range(1, len(parts) + 1)
    )


def _collect_imports(repo_root: Path) -> list[_Import]:
    modules = _discover_modules(Path(repo_root))
    imports: list[_Import] = []
    for module in modules.values():
        imports.extend(_module_imports(module, modules))
    return imports


def _discover_modules(repo_root: Path) -> dict[str, _Module]:
    """Map module names to parsed modules; the first path in sorted order wins."""
    try:
        root = repo_root.resolve()
    except (OSError, RuntimeError):
        return {}
    if not root.is_dir():
        return {}

    modules: dict[str, _Module] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith(".")
        )
        base = Path(dirpath)
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            path = base / name
            rel = path.relative_to(root)
            module_name = _module_name(rel)
            if module_name is None or module_name in modules:
                continue
            tree = _parse(path)
            if tree is None:
                continue
            modules[module_name] = _Module(
                module_name, rel.as_posix(), name == "__init__.py", tree
            )
    return modules


def _module_name(rel: Path) -> str | None:
    parts = list(rel.with_suffix("").parts)
    if len(parts) > 1 and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def _parse(path: Path) -> ast.Module | None:
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        source = path.read_bytes()
        return ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _module_imports(module: _Module, modules: dict[str, _Module]) -> Iterable[_Import]:
    for node, type_checking in _import_nodes(module.tree.body, False):
        for imported in _imported_names(node, module):
            internal = _resolve_internal(imported, modules)
            yield _Import(
                importer=module.name,
                imported=internal or imported,
                internal=internal is not None,
                relpath=module.relpath,
                line=node.lineno,
                type_checking=type_checking,
            )


def _import_nodes(
    body: Iterable[ast.stmt], type_checking: bool
) -> Iterable[tuple[ast.Import | ast.ImportFrom, bool]]:
    """Yield every import statement with whether it sits under ``if TYPE_CHECKING``."""
    for stmt in body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            yield stmt, type_checking
            continue
        if isinstance(stmt, ast.If) and _is_type_checking(stmt.test):
            yield from _import_nodes(stmt.body, True)
            yield from _import_nodes(stmt.orelse, type_checking)
            continue
        for field in ("body", "orelse", "finalbody", "handlers", "cases"):
            children = getattr(stmt, field, None)
            if not isinstance(children, list):
                continue
            for child in children:
                if isinstance(child, (ast.ExceptHandler, ast.match_case)):
                    yield from _import_nodes(child.body, type_checking)
                else:
                    yield from _import_nodes([child], type_checking)


def _is_type_checking(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _imported_names(node: ast.Import | ast.ImportFrom, module: _Module) -> list[str]:
    """Return absolute dotted names imported by ``node``; unresolvable ones are dropped."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base = _absolute_from_module(node, module)
    if base is None:
        return []
    return [base if alias.name == "*" else f"{base}.{alias.name}" for alias in node.names]


def _absolute_from_module(node: ast.ImportFrom, module: _Module) -> str | None:
    if node.level == 0:
        return node.module
    package = module.name if module.is_package else module.name.rpartition(".")[0]
    parts = package.split(".") if package else []
    keep = len(parts) - (node.level - 1)
    if keep <= 0:
        return None
    return ".".join([*parts[:keep], *([node.module] if node.module else [])])


def _resolve_internal(name: str, modules: dict[str, _Module]) -> str | None:
    """Return the longest dotted prefix of ``name`` that is a discovered module."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in modules:
            return candidate
    return None


def _strongly_connected_components(graph: dict[str, list[str]]) -> list[list[str]]:
    """Return sorted components with more than one module."""
    reverse: dict[str, list[str]] = {}
    for node, targets in graph.items():
        for target in targets:
            reverse.setdefault(target, []).append(node)

    assigned: set[str] = set()
    components: list[list[str]] = []
    for node in sorted(graph):
        if node in assigned:
            continue
        component = _reachable(graph, node) & _reachable(reverse, node)
        assigned.update(component)
        if len(component) > 1:
            components.append(sorted(component))
    return sorted(components)


def _reachable(graph: dict[str, list[str]], start: str) -> set[str]:
    seen = {start}
    queue = deque([start])
    while queue:
        for target in graph.get(queue.popleft(), ()):
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def _shortest_cycle(graph: dict[str, list[str]], component: list[str]) -> tuple[str, ...]:
    """Return the shortest cycle through the smallest module of ``component``."""
    start = component[0]
    members = set(component)
    parents: dict[str, str] = {}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for target in graph.get(node, ()):
            if target == start:
                path = [node]
                while path[-1] != start:
                    path.append(parents[path[-1]])
                return tuple(reversed(path))
            if target in members and target not in parents:
                parents[target] = node
                queue.append(target)
    raise AssertionError("strongly connected component without a cycle")  # pragma: no cover
