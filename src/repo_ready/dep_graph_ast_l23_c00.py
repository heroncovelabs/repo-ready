"""AST-based Python import dependency extraction (stdlib ``ast`` only).

Modules are identified by dotted names derived from repository-relative
POSIX paths: ``pkg/sub/mod.py`` -> ``pkg.sub.mod`` and ``pkg/__init__.py``
-> ``pkg`` (a package). Relative imports are resolved against the importing
module's package. Only imports that name a module in the analysed set become
edges; external imports (``os``, ``json``...) are ignored.
"""

import ast
import os
from pathlib import Path, PurePosixPath
from typing import Dict, List, Mapping, Set, Tuple


class ImportParseError(ValueError):
    """Raised when a source cannot be parsed or a relative import cannot be resolved."""


def module_name_from_path(relpath: str) -> Tuple[str, bool]:
    """Map a repository-relative ``.py`` POSIX path to ``(dotted_name, is_package)``.

    Raises ``TypeError`` for non-string input and ``ValueError`` for empty,
    absolute, non-``.py``, traversal-containing or unnamed paths.
    """
    if not isinstance(relpath, str):
        raise TypeError("relpath must be a string")
    if not relpath.strip():
        raise ValueError("relpath must be a non-empty string")
    if "\\" in relpath:
        raise ValueError(f"relpath must use forward slashes: {relpath!r}")
    if not relpath.endswith(".py"):
        raise ValueError(f"relpath must end with '.py': {relpath!r}")
    path = PurePosixPath(relpath)
    if path.is_absolute():
        raise ValueError(f"relpath must be relative: {relpath!r}")
    parts = list(path.parts)
    if any(part in ("", "..") for part in parts):
        raise ValueError(f"relpath must not contain '..' or empty parts: {relpath!r}")
    stem = parts[-1][: -len(".py")]
    parts[-1] = stem
    is_package = stem == "__init__"
    if is_package:
        parts = parts[:-1]
    if not parts or any(part == "" for part in parts):
        raise ValueError(f"relpath does not name a module: {relpath!r}")
    return ".".join(parts), is_package


def _prefixes(dotted: str) -> List[str]:
    parts = dotted.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts) + 1)]


def _resolve_from_base(node: ast.ImportFrom, module_name: str, is_package: bool) -> str:
    """Return the absolute dotted base of a ``from ... import`` statement."""
    level = node.level or 0
    if level == 0:
        return node.module or ""
    package = module_name if is_package else module_name.rpartition(".")[0]
    parts = package.split(".") if package else []
    up = level - 1
    if up > len(parts):
        raise ImportParseError(
            f"relative import goes beyond top-level package in {module_name}"
        )
    base_parts = parts[: len(parts) - up]
    if node.module:
        base_parts = base_parts + node.module.split(".")
    return ".".join(base_parts)


def parse_imports(source: str, module_name: str, is_package: bool = False) -> List[str]:
    """Return the sorted candidate dotted names imported by ``source``.

    Candidates are not filtered against any module index: for
    ``import a.b`` both ``a`` and ``a.b`` are returned; for
    ``from x import y`` both ``x`` and ``x.y`` are returned. Star imports
    contribute only their base module. Imports nested in functions or
    blocks are included.

    Raises ``ImportParseError`` on syntax errors or relative imports that
    climb above the top-level package.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if not isinstance(module_name, str) or not module_name.strip():
        raise ValueError("module_name must be a non-empty string")
    if not isinstance(is_package, bool):
        raise TypeError("is_package must be a bool")
    try:
        tree = ast.parse(source, filename=module_name)
    except SyntaxError as exc:
        raise ImportParseError(
            f"syntax error in {module_name}: line {exc.lineno}: {exc.msg}"
        ) from exc
    except ValueError as exc:
        raise ImportParseError(f"cannot parse {module_name}: {exc}") from exc

    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.update(_prefixes(alias.name))
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_base(node, module_name, is_package)
            if base:
                found.add(base)
            for alias in node.names:
                if alias.name == "*":
                    continue
                found.add(f"{base}.{alias.name}" if base else alias.name)
    return sorted(found)


def build_import_graph(sources: Mapping[str, str]) -> Dict[str, object]:
    """Build the package-local import graph from ``{relpath: source}``.

    Returns a dict with:
      - ``nodes``: sorted list of dotted module names;
      - ``edges``: ``{module: sorted list of imported analysed modules}``
        (every node has a key; self-imports are dropped);
      - ``syntax_errors``: ``{relpath: message}`` for files that failed to
        parse; such modules remain nodes with no outgoing edges.

    Raises ``TypeError`` for a non-mapping input and ``ValueError`` for
    invalid paths or two files mapping to the same module name.
    """
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of relpath to source text")
    index: Dict[str, str] = {}
    packages: Dict[str, bool] = {}
    for relpath in sorted(sources):
        module, is_package = module_name_from_path(relpath)
        if module in index:
            raise ValueError(
                f"duplicate module {module!r}: {index[module]} and {relpath}"
            )
        index[module] = relpath
        packages[module] = is_package

    edges: Dict[str, List[str]] = {}
    syntax_errors: Dict[str, str] = {}
    for module in sorted(index):
        relpath = index[module]
        try:
            candidates = parse_imports(sources[relpath], module, packages[module])
        except ImportParseError as exc:
            syntax_errors[relpath] = str(exc)
            candidates = []
        edges[module] = sorted(
            {c for c in candidates if c in index and c != module}
        )
    return {
        "nodes": sorted(index),
        "edges": edges,
        "syntax_errors": dict(sorted(syntax_errors.items())),
    }


def build_import_graph_from_directory(root) -> Dict[str, object]:
    """Read every ``*.py`` file under ``root`` and build its import graph.

    Raises ``NotADirectoryError`` when ``root`` is not an existing directory.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    sources: Dict[str, str] = {}
    for path in sorted(root_path.rglob("*.py")):
        if not path.is_file():
            continue
        rel = path.relative_to(root_path).as_posix()
        sources[rel] = path.read_text(encoding="utf-8")
    return build_import_graph(sources)
