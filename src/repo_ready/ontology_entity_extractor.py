"""Map Python modules, classes, public functions and test files to a graph.

``extract_entities(sources, visibility="public")`` is a pure, standard-library
analysis of source text the caller already read from a public repo or a
private repo checkout.  Sources are parsed with :mod:`ast`; nothing is
imported or executed, so the same input always yields the same graph.

Inputs
------
``sources`` maps a repository-relative ``.py`` path to its source text, for
example ``{"src/pkg/util.py": "def helper(): ..."}``.  ``visibility`` is
``"public"`` or ``"private"`` and is reported as ``"public repo"`` or
``"private repo"`` in the output.

Paths use ``/`` (``\\`` is accepted and converted).  A leading ``src/``
segment is dropped, ``.py`` is removed and a trailing ``__init__`` names its
package, so ``"src/pkg/__init__.py"`` is module ``pkg``.  A file is a test file
when any directory is named ``tests`` or ``test``, or its file name matches
``test_*.py``, ``*_test.py`` or ``conftest.py``.

Entities
--------
* ``module`` -- every non-test file, id ``module:<dotted name>``.
* ``test`` -- every test file, id ``test:<dotted name>``.
* ``class`` -- public top-level classes of non-test modules,
  id ``class:<module>.<Class>``.
* ``function`` -- public top-level functions and public methods of public
  classes in non-test modules, id ``function:<module>.<name>`` or
  ``function:<module>.<Class>.<name>``.

A name is public when it does not start with an underscore; dunder methods
such as ``__init__`` are therefore excluded.

Edges
-----
* ``defines`` -- a module defines a class or function; a class defines a
  method.
* ``imports`` -- a module imports another module of the same repository.
* ``tests`` -- a test file imports a module of the same repository.
* ``inherits`` -- a class derives from another class of the same repository.

Imports of third-party or standard-library modules are ignored.  ``from pkg
import name`` targets ``pkg.name`` when that is a module and otherwise the
longest prefix of ``pkg`` that is a module; relative imports are resolved
against the importing package.  Imports nested in functions count too.
Self-imports produce no edge.

Output
------
An :class:`EntityGraph` whose nodes are ordered by id and whose edges are
de-duplicated and ordered by ``(source, kind, target)``.
:meth:`EntityGraph.to_json` renders it with sorted keys.

Errors
------
``TypeError`` when ``sources`` is not a mapping or a path or source is not a
string.  ``ValueError`` for an unknown visibility, a blank, absolute,
non-``.py`` or otherwise malformed path, two paths naming the same module, or
source text that does not parse (the message names the path and line).
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "EDGE_KINDS",
    "NODE_KINDS",
    "SCHEMA_VERSION",
    "VISIBILITY_LABELS",
    "Edge",
    "Entity",
    "EntityGraph",
    "extract_entities",
]

SCHEMA_VERSION = 1
VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}
NODE_KINDS = ("module", "test", "class", "function")
EDGE_KINDS = ("defines", "imports", "tests", "inherits")

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TEST_DIRECTORIES = frozenset({"tests", "test"})


@dataclass(frozen=True)
class Entity:
    """A graph node: a module, test file, class or public function."""

    id: str
    kind: str
    name: str
    path: str
    line: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "path": self.path,
            "line": self.line,
        }


@dataclass(frozen=True)
class Edge:
    """A typed, directed relation from ``source`` to ``target`` node ids."""

    source: str
    target: str
    kind: str

    def to_dict(self) -> dict[str, str]:
        return {"source": self.source, "target": self.target, "kind": self.kind}


@dataclass(frozen=True)
class EntityGraph:
    """The extracted entities and their typed dependency edges."""

    visibility: str
    nodes: tuple[Entity, ...]
    edges: tuple[Edge, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "visibility": self.visibility,
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "summary": {
                "nodes": {
                    kind: sum(node.kind == kind for node in self.nodes)
                    for kind in NODE_KINDS
                },
                "edges": {
                    kind: sum(edge.kind == kind for edge in self.edges)
                    for kind in EDGE_KINDS
                },
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


@dataclass(frozen=True)
class _SourceFile:
    path: str
    module: str
    is_package: bool
    is_test: bool
    tree: ast.Module


def extract_entities(
    sources: Mapping[str, str], visibility: str = "public"
) -> EntityGraph:
    """Return the entity graph for ``sources``.

    See the module docstring for path handling, the extracted entities and
    the edge kinds.

    Raises:
        TypeError: an argument, path or source has the wrong type.
        ValueError: the visibility, a path or a source text is invalid.
    """
    if visibility not in VISIBILITY_LABELS:
        raise ValueError(
            f"visibility must be one of {sorted(VISIBILITY_LABELS)}, got {visibility!r}"
        )
    files = _parse_sources(sources)
    modules = {file.module for file in files if not file.is_test}
    nodes: dict[str, Entity] = {}
    for file in files:
        kind = "test" if file.is_test else "module"
        node_id = f"{kind}:{file.module}"
        nodes[node_id] = Entity(node_id, kind, file.module, file.path, 1)
        if not file.is_test:
            nodes.update(_definitions(file))
    classes = {node.name for node in nodes.values() if node.kind == "class"}
    edges: set[Edge] = set()
    for file in files:
        edges.update(_import_edges(file, modules))
        if not file.is_test:
            edges.update(_definition_edges(file))
            edges.update(_inheritance_edges(file, classes))
    return EntityGraph(
        visibility=VISIBILITY_LABELS[visibility],
        nodes=tuple(nodes[node_id] for node_id in sorted(nodes)),
        edges=tuple(sorted(edges, key=lambda e: (e.source, e.kind, e.target))),
    )


def _parse_sources(sources: Mapping[str, str]) -> list[_SourceFile]:
    """Validate and parse ``sources`` into files ordered by path."""
    if not isinstance(sources, Mapping):
        raise TypeError(f"sources must be a mapping, got {type(sources).__name__}")
    files: list[_SourceFile] = []
    seen: dict[tuple[bool, str], str] = {}
    for raw_path, text in sources.items():
        path, module, is_package, is_test = _classify_path(raw_path)
        if not isinstance(text, str):
            raise TypeError(
                f"source of {raw_path!r} must be a string, got {type(text).__name__}"
            )
        key = (is_test, module)
        if key in seen:
            raise ValueError(
                f"paths {seen[key]!r} and {path!r} both name module {module!r}"
            )
        seen[key] = path
        try:
            tree = ast.parse(text, filename=path)
        except SyntaxError as error:
            raise ValueError(
                f"cannot parse {path!r} at line {error.lineno}: {error.msg}"
            ) from None
        files.append(_SourceFile(path, module, is_package, is_test, tree))
    return sorted(files, key=lambda file: file.path)


def _classify_path(raw: object) -> tuple[str, str, bool, bool]:
    """Return ``(path, module, is_package, is_test)`` for a source path."""
    if not isinstance(raw, str):
        raise TypeError(f"paths must be strings, got {type(raw).__name__}")
    path = raw.strip().replace("\\", "/")
    if not path:
        raise ValueError("path must not be blank")
    if path.startswith("/") or re.match(r"[A-Za-z]:/", path):
        raise ValueError(f"path must be repository-relative: {raw!r}")
    if not path.endswith(".py"):
        raise ValueError(f"path is not a Python source file: {raw!r}")
    parts = path[: -len(".py")].split("/")
    if not all(_IDENTIFIER.fullmatch(part) for part in parts):
        raise ValueError(f"path does not name an importable module: {raw!r}")
    file_name = parts[-1]
    is_test = (
        any(part in _TEST_DIRECTORIES for part in parts[:-1])
        or file_name.startswith("test_")
        or file_name.endswith("_test")
        or file_name == "conftest"
    )
    if parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    is_package = parts[-1] == "__init__" and len(parts) > 1
    if is_package:
        parts = parts[:-1]
    return path, ".".join(parts), is_package, is_test


def _is_public(name: str) -> bool:
    return not name.startswith("_")


def _public_classes(file: _SourceFile) -> list[ast.ClassDef]:
    return [
        node
        for node in file.tree.body
        if isinstance(node, ast.ClassDef) and _is_public(node.name)
    ]


def _public_functions(
    body: list[ast.stmt],
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [
        node
        for node in body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and _is_public(node.name)
    ]


def _definitions(file: _SourceFile) -> dict[str, Entity]:
    """Return the class and function nodes defined by a non-test module."""
    found: dict[str, Entity] = {}

    def add(kind: str, name: str, line: int) -> None:
        node_id = f"{kind}:{name}"
        found[node_id] = Entity(node_id, kind, name, file.path, line)

    for function in _public_functions(file.tree.body):
        add("function", f"{file.module}.{function.name}", function.lineno)
    for cls in _public_classes(file):
        class_name = f"{file.module}.{cls.name}"
        add("class", class_name, cls.lineno)
        for method in _public_functions(cls.body):
            add("function", f"{class_name}.{method.name}", method.lineno)
    return found


def _definition_edges(file: _SourceFile) -> set[Edge]:
    """Return the ``defines`` edges of a non-test module."""
    module_id = f"module:{file.module}"
    edges = {
        Edge(module_id, f"function:{file.module}.{function.name}", "defines")
        for function in _public_functions(file.tree.body)
    }
    for cls in _public_classes(file):
        class_name = f"{file.module}.{cls.name}"
        edges.add(Edge(module_id, f"class:{class_name}", "defines"))
        edges.update(
            Edge(f"class:{class_name}", f"function:{class_name}.{method.name}", "defines")
            for method in _public_functions(cls.body)
        )
    return edges


def _resolve_from(file: _SourceFile, node: ast.ImportFrom) -> str | None:
    """Return the absolute module named by a ``from ... import`` statement."""
    if node.level == 0:
        return node.module
    package = file.module.split(".")
    if not file.is_package:
        package = package[:-1]
    if node.level - 1 > len(package):
        return None
    base = package[: len(package) - (node.level - 1)]
    if node.module:
        base.extend(node.module.split("."))
    return ".".join(base) or None


def _import_aliases(file: _SourceFile) -> dict[str, str]:
    """Map local names bound by top-level imports to dotted qualified names."""
    aliases: dict[str, str] = {}
    for node in file.tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    head = alias.name.split(".", 1)[0]
                    aliases[head] = head
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from(file, node)
            if base is None:
                continue
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = f"{base}.{alias.name}"
    return aliases


def _import_edges(file: _SourceFile, modules: set[str]) -> set[Edge]:
    """Return ``imports`` (or, for test files, ``tests``) edges of a file."""
    targets: set[str] = set()
    for node in ast.walk(file.tree):
        if isinstance(node, ast.Import):
            targets.update(
                target
                for alias in node.names
                if (target := _longest_module(alias.name, modules))
            )
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from(file, node)
            if base is None:
                continue
            for alias in node.names:
                candidate = f"{base}.{alias.name}"
                if alias.name != "*" and candidate in modules:
                    targets.add(candidate)
                elif target := _longest_module(base, modules):
                    targets.add(target)
    if file.is_test:
        source, kind = f"test:{file.module}", "tests"
    else:
        source, kind = f"module:{file.module}", "imports"
        targets.discard(file.module)
    return {Edge(source, f"module:{target}", kind) for target in targets}


def _longest_module(dotted: str, modules: set[str]) -> str | None:
    """Return the longest prefix of ``dotted`` that is a repository module."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        prefix = ".".join(parts[:cut])
        if prefix in modules:
            return prefix
    return None


def _dotted_name(node: ast.expr) -> str | None:
    """Return ``a.b.c`` for a ``Name``/``Attribute`` chain, else ``None``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = _dotted_name(node.value)
        return None if owner is None else f"{owner}.{node.attr}"
    return None


def _inheritance_edges(file: _SourceFile, classes: set[str]) -> set[Edge]:
    """Return ``inherits`` edges for the public classes of a module."""
    aliases = _import_aliases(file)
    local = {node.name for node in file.tree.body if isinstance(node, ast.ClassDef)}
    edges: set[Edge] = set()
    for cls in _public_classes(file):
        for base in cls.bases:
            dotted = _dotted_name(base)
            if dotted is None:
                continue
            head, _, rest = dotted.partition(".")
            if head in local:
                qualified = f"{file.module}.{dotted}"
            elif head in aliases:
                qualified = aliases[head] + (f".{rest}" if rest else "")
            else:
                continue
            if qualified in classes:
                edges.add(
                    Edge(f"class:{file.module}.{cls.name}", f"class:{qualified}", "inherits")
                )
    return edges
