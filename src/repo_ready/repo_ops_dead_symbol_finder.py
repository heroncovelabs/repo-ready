"""Find private helper functions that their own module never references.

``find_dead_private_helpers(modules)`` parses Python source with :mod:`ast`
and reports module-level private helpers that nothing else in the same module
uses.  It is a pure, standard-library analysis: source text is parsed, never
imported or executed, so it behaves the same on a public repo or a private
repo checkout.

Inputs
------
``modules`` maps a module name or path (for example ``"pkg/util.py"``) to its
source text.  Module names are stripped of surrounding whitespace and must not
be blank.

What counts as a private helper
-------------------------------
A ``def`` or ``async def`` whose name starts with a single underscore (dunder
names such as ``__getattr__`` are protocol hooks, not helpers) defined at
module level, including inside module-level ``if``/``try``/``with``/``for``/
``while`` blocks.  Methods and nested functions are not considered.  Decorated
helpers are never reported, because a decorator may register them elsewhere.

What counts as a reference
--------------------------
Any load of the bare name anywhere in the module (calls, callbacks, aliases,
default arguments, class bodies) and any string listed in a module-level
``__all__``.  A helper's own body does not keep it alive, so a helper that only
calls itself is still reported.

Output
------
One :class:`DeadSymbol` per unreferenced helper name, at the line of its first
definition, ordered by ``(module, line, name)``.

Errors
------
``TypeError`` when ``modules`` is not a mapping or a module name or source is
not a string.  ``ValueError`` for a blank or duplicate (after stripping) module
name, or source that does not parse.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["DeadSymbol", "find_dead_private_helpers", "find_dead_in_source"]

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
_BLOCK_FIELDS = ("body", "orelse", "finalbody", "handlers")
_BLOCK_STATEMENTS = (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith,
                     ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler)


@dataclass(frozen=True)
class DeadSymbol:
    """A private helper ``name`` defined in ``module`` at ``line`` but unused."""

    module: str
    name: str
    line: int

    def to_dict(self) -> dict[str, Any]:
        return {"module": self.module, "name": self.name, "line": self.line}


def find_dead_private_helpers(modules: Mapping[str, str]) -> list[DeadSymbol]:
    """Return the unreferenced private helpers of every module in ``modules``.

    See the module docstring for which functions are helpers and which uses
    count as references.

    Raises:
        TypeError: ``modules``, a module name or a source has the wrong type.
        ValueError: a module name is blank or duplicated, or a source does
            not parse.
    """
    if not isinstance(modules, Mapping):
        raise TypeError(f"modules must be a mapping, got {type(modules).__name__}")
    sources: dict[str, str] = {}
    for raw_module, source in modules.items():
        if not isinstance(raw_module, str):
            raise TypeError(
                f"module names must be strings, got {type(raw_module).__name__}"
            )
        module = raw_module.strip()
        if not module:
            raise ValueError("module name must not be blank")
        if module in sources:
            raise ValueError(f"duplicate module name: {module!r}")
        sources[module] = source
    dead: list[DeadSymbol] = []
    for module, source in sources.items():
        dead.extend(find_dead_in_source(module, source))
    return sorted(dead, key=lambda symbol: (symbol.module, symbol.line, symbol.name))


def find_dead_in_source(module: str, source: str) -> list[DeadSymbol]:
    """Return the unreferenced private helpers of one module's ``source``.

    Raises:
        TypeError: ``source`` is not a string.
        ValueError: ``source`` does not parse as Python.
    """
    if not isinstance(source, str):
        raise TypeError(
            f"source of {module!r} must be a string, got {type(source).__name__}"
        )
    try:
        tree = ast.parse(source, filename=module)
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"source of {module!r} does not parse: {error}") from error

    first_line: dict[str, int] = {}
    decorated: set[str] = set()
    helper_nodes: dict[int, str] = {}
    for node in _module_level_functions(tree.body):
        if not _is_private_name(node.name):
            continue
        first_line.setdefault(node.name, node.lineno)
        helper_nodes[id(node)] = node.name
        if node.decorator_list:
            decorated.add(node.name)

    used = _referenced_names(tree, helper_nodes) | _exported_names(tree.body)
    return sorted(
        (
            DeadSymbol(module=module, name=name, line=line)
            for name, line in first_line.items()
            if name not in used and name not in decorated
        ),
        key=lambda symbol: (symbol.line, symbol.name),
    )


def _is_private_name(name: str) -> bool:
    """Return whether ``name`` is private but not a dunder hook."""
    if name.startswith("__") and name.endswith("__"):
        return False
    return name.startswith("_") and name.strip("_") != ""


def _module_level_functions(body: list[ast.stmt]) -> Iterator[_FunctionNode]:
    """Yield functions defined at module level, inside module-level blocks too."""
    for statement in body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield statement
        elif isinstance(statement, _BLOCK_STATEMENTS):
            for field in _BLOCK_FIELDS:
                yield from _module_level_functions(getattr(statement, field, []))


def _referenced_names(tree: ast.Module, helper_nodes: Mapping[int, str]) -> set[str]:
    """Return names loaded in ``tree``, ignoring a helper's uses of itself.

    ``helper_nodes`` maps ``id()`` of each helper definition to its name; a
    load of that name inside the definition does not count.
    """
    used: set[str] = set()
    stack: list[tuple[ast.AST, str | None]] = [(tree, None)]
    while stack:
        node, owner = stack.pop()
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id != owner
        ):
            used.add(node.id)
        child_owner = helper_nodes.get(id(node), owner)
        stack.extend((child, child_owner) for child in ast.iter_child_nodes(node))
    return used


def _exported_names(body: list[ast.stmt]) -> set[str]:
    """Return string names listed in module-level ``__all__`` assignments."""
    exported: set[str] = set()
    for statement in body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, (ast.AugAssign, ast.AnnAssign)):
            targets = [statement.target]
        else:
            continue
        if statement.value is None or not any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in targets
        ):
            continue
        if isinstance(statement.value, (ast.List, ast.Tuple, ast.Set)):
            exported.update(
                element.value
                for element in statement.value.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            )
    return exported
