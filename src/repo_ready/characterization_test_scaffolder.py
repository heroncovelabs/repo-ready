"""Scaffold pytest characterization tests for public symbols that no test exercises.

Before a modernization refactor, every public function and class should be
pinned by a characterization test so that behaviour changes are noticed.
:func:`discover_untested_symbols` parses source and test modules with
:mod:`ast` (nothing is imported or executed) and returns the public symbols no
test touches; :func:`generate_characterization_stub` turns them into a pytest
module that pins their signatures and lists boundary inputs whose observed
results the developer records before refactoring.

Public symbols
--------------
Top-level ``def``, ``async def`` and ``class`` statements are candidates.  When
a module assigns a literal list or tuple of strings to ``__all__`` only those
names are public; otherwise every name without a leading underscore is.  When a
name is defined twice the later definition wins, as it does at runtime.  A
class's signature is that of its own ``__init__`` without the receiver; a class
without an explicit ``__init__`` has no pinned signature.

Coverage
--------
A test module covers ``module.name`` when it imports the name directly
(``from module import name``), or when it imports the module (``import module``,
``from package import leaf`` or ``from module import *``) and refers to
``name`` as an identifier or attribute anywhere.  Relative imports are ignored.

Boundary inputs
---------------
Each required parameter gets boundary values chosen from its annotation (see
:func:`boundary_values`).  The first case uses the first value of every
parameter; each further case varies one parameter, so the number of cases grows
linearly with the parameter count.  All output is deterministic and only the
Python standard library is used.
"""

from __future__ import annotations

import ast
import keyword
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "KINDS",
    "ParamSpec",
    "PublicSymbol",
    "boundary_values",
    "discover_untested_symbols",
    "generate_characterization_stub",
]

FUNCTION = "function"
ASYNC_FUNCTION = "async_function"
CLASS = "class"
KINDS = (FUNCTION, ASYNC_FUNCTION, CLASS)

_FALLBACK = ("None",)
_BOUNDARY_VALUES = {
    "int": ("0", "1", "-1"),
    "float": ("0.0", "1.0", "-1.0"),
    "bool": ("False", "True"),
    "str": ("''", "'a'"),
    "bytes": ("b''", "b'a'"),
    "list": ("[]",),
    "List": ("[]",),
    "Sequence": ("[]",),
    "tuple": ("()",),
    "Tuple": ("()",),
    "dict": ("{}",),
    "Dict": ("{}",),
    "Mapping": ("{}",),
    "set": ("set()",),
    "Set": ("set()",),
    "frozenset": ("frozenset()",),
    "None": ("None",),
}


@dataclass(frozen=True)
class ParamSpec:
    """One parameter: ``kind`` is an :class:`inspect.Parameter` kind name.

    ``annotation`` and ``default`` hold source text, or ``None`` when absent.
    """

    name: str
    kind: str
    annotation: str | None = None
    default: str | None = None

    @property
    def required(self) -> bool:
        """Whether a call must supply this parameter."""
        return self.default is None and self.kind not in ("VAR_POSITIONAL", "VAR_KEYWORD")


@dataclass(frozen=True)
class PublicSymbol:
    """A public top-level function or class of ``module``.

    ``kind`` is one of :data:`KINDS`.  ``signature`` is the rendered parameter
    list (with return annotation), or ``None`` for a class without ``__init__``.
    """

    module: str
    name: str
    kind: str
    lineno: int
    params: tuple[ParamSpec, ...] = ()
    signature: str | None = None


def discover_untested_symbols(
    src_map: Mapping[str, str], test_map: Mapping[str, str]
) -> list[PublicSymbol]:
    """Return the public symbols of ``src_map`` that no module in ``test_map`` covers.

    Args:
        src_map: Dotted module name -> source text.
        test_map: Test label (for example a file path) -> source text.

    Returns:
        The uncovered symbols sorted by module, line number and name.

    Raises ``ValueError`` for a key of ``src_map`` that is not a dotted module
    name and for source that does not parse, and ``TypeError`` for source that
    is not a string.
    """
    symbols: list[PublicSymbol] = []
    for module in sorted(src_map):
        _check_module_name(module)
        tree = _parse(src_map[module], f"source module {module!r}")
        symbols.extend(_public_symbols(module, tree))

    usages = [
        _test_usage(_parse(test_map[label], f"test module {label!r}"), src_map)
        for label in sorted(test_map)
    ]
    return [symbol for symbol in symbols if not any(_covers(usage, symbol) for usage in usages)]


def generate_characterization_stub(module_name: str, symbols: Iterable[PublicSymbol]) -> str:
    """Return the source of a pytest module characterizing ``symbols`` of ``module_name``.

    Every symbol gets a ``test_<name>_signature`` test that pins its parameter
    names and kinds (or only that it is a class when it has no ``__init__``).
    Symbols with a signature also get a skipped, parametrized
    ``test_<name>_boundary_inputs`` test whose ``...`` placeholders are to be
    replaced with the observed results.  Symbols are emitted in source order
    and duplicates are dropped, so the output depends only on the input set.

    Raises ``ValueError`` for an invalid ``module_name`` or a symbol that
    belongs to another module or has an unknown kind.
    """
    _check_module_name(module_name)
    unique: dict[tuple[int, str, str], PublicSymbol] = {}
    for symbol in symbols:
        if symbol.module != module_name:
            raise ValueError(f"symbol {symbol.name!r} belongs to {symbol.module!r}, not {module_name!r}")
        if symbol.kind not in KINDS:
            raise ValueError(f"symbol {symbol.name!r} has unknown kind {symbol.kind!r}")
        unique.setdefault((symbol.lineno, symbol.name, symbol.kind), symbol)
    ordered = [unique[key] for key in sorted(unique)]

    header = (
        f'"""Characterization tests pinning the public behaviour of ``{module_name}``.\n'
        "\n"
        "Generated by repo_ready.characterization_test_scaffolder: the signature tests\n"
        "pin the current interface; replace each ``...`` in the skipped boundary tests\n"
        "with the observed result and remove the skip marker before refactoring.\n"
        '"""'
    )
    if not ordered:
        return header + "\n"

    pinned = [symbol for symbol in ordered if symbol.signature is not None]
    stdlib = ["import inspect"]
    if any(symbol.kind == ASYNC_FUNCTION for symbol in pinned):
        stdlib.insert(0, "import asyncio")
    imports = ["\n".join(stdlib)]
    if pinned:
        imports.append("import pytest")
    imports.append(f"import {module_name} as subject")

    blocks = [header, "\n\n".join(imports)]
    for symbol in ordered:
        blocks.append(_signature_test(symbol))
        if symbol.signature is not None:
            blocks.append(_boundary_test(symbol))
    return "\n\n\n".join(blocks) + "\n"


def boundary_values(annotation: str | None) -> tuple[str, ...]:
    """Return boundary argument literals (as source text) for an annotation.

    Builtin scalars get their zero/empty value and small neighbours (``int`` ->
    ``0, 1, -1``), containers their empty value, ``Optional[X]``, ``X | None``
    and ``Union`` combine their members' values, quoted forward references are
    resolved, and anything else (including a missing annotation) gets ``None``.
    """
    if annotation is None:
        return _FALLBACK
    try:
        node = ast.parse(annotation.strip(), mode="eval").body
    except SyntaxError:
        return _FALLBACK
    return _values_for(node)


def _values_for(node: ast.expr) -> tuple[str, ...]:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return boundary_values(node.value)
        return ("None",) if node.value is None else _FALLBACK
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _merge(_values_for(node.left), _values_for(node.right))
    if isinstance(node, ast.Subscript):
        base = _leaf_name(node.value)
        members = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if base == "Optional":
            return _merge(_values_for(members[0]), ("None",))
        if base == "Union":
            return _merge(*(_values_for(member) for member in members))
        if base == "Annotated":
            return _values_for(members[0])
        return _BOUNDARY_VALUES.get(base, _FALLBACK)
    return _BOUNDARY_VALUES.get(_leaf_name(node), _FALLBACK)


def _merge(*groups: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for group in groups for value in group))


def _leaf_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _check_module_name(name: object) -> None:
    parts = name.split(".") if isinstance(name, str) else [""]
    if not all(part.isidentifier() and not keyword.iskeyword(part) for part in parts):
        raise ValueError(f"invalid module name: {name!r}")


def _parse(source: object, what: str) -> ast.Module:
    if not isinstance(source, str):
        raise TypeError(f"{what} must be source text, got {type(source).__name__}")
    try:
        return ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"cannot parse {what}: {exc.msg} (line {exc.lineno})") from None


def _public_symbols(module: str, tree: ast.Module) -> list[PublicSymbol]:
    exported = _dunder_all(tree)
    found: dict[str, PublicSymbol] = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        public = node.name in exported if exported is not None else not node.name.startswith("_")
        if not public:
            continue
        found.pop(node.name, None)
        if isinstance(node, ast.ClassDef):
            found[node.name] = _class_symbol(module, node)
        else:
            kind = ASYNC_FUNCTION if isinstance(node, ast.AsyncFunctionDef) else FUNCTION
            found[node.name] = PublicSymbol(
                module, node.name, kind, node.lineno, _params(node.args), _signature(node.args, node.returns)
            )
    return sorted(found.values(), key=lambda symbol: (symbol.lineno, symbol.name))


def _dunder_all(tree: ast.Module) -> set[str] | None:
    """Return the names of a literal module-level ``__all__``, or ``None`` without one."""
    exported = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if not any(isinstance(target, ast.Name) and target.id == "__all__" for target in targets):
            continue
        if isinstance(value, (ast.List, ast.Tuple)) and all(
            isinstance(item, ast.Constant) and isinstance(item.value, str) for item in value.elts
        ):
            exported = {item.value for item in value.elts}
        else:
            exported = None
    return exported


def _class_symbol(module: str, node: ast.ClassDef) -> PublicSymbol:
    inits = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "__init__"]
    if not inits:
        return PublicSymbol(module, node.name, CLASS, node.lineno)
    args = inits[-1].args
    without_receiver = ast.arguments(
        posonlyargs=args.posonlyargs[1:],
        args=args.args if args.posonlyargs else args.args[1:],
        vararg=args.vararg,
        kwonlyargs=args.kwonlyargs,
        kw_defaults=args.kw_defaults,
        kwarg=args.kwarg,
        defaults=args.defaults,
    )
    return PublicSymbol(
        module, node.name, CLASS, node.lineno, _params(without_receiver), _signature(without_receiver, None)
    )


def _params(args: ast.arguments) -> tuple[ParamSpec, ...]:
    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    specs = [
        _spec(arg, "POSITIONAL_ONLY" if index < len(args.posonlyargs) else "POSITIONAL_OR_KEYWORD", default)
        for index, (arg, default) in enumerate(zip(positional, defaults))
    ]
    if args.vararg is not None:
        specs.append(_spec(args.vararg, "VAR_POSITIONAL", None))
    specs.extend(_spec(arg, "KEYWORD_ONLY", default) for arg, default in zip(args.kwonlyargs, args.kw_defaults))
    if args.kwarg is not None:
        specs.append(_spec(args.kwarg, "VAR_KEYWORD", None))
    return tuple(specs)


def _spec(arg: ast.arg, kind: str, default: ast.expr | None) -> ParamSpec:
    return ParamSpec(arg.arg, kind, _source(arg.annotation), _source(default))


def _source(node: ast.expr | None) -> str | None:
    return None if node is None else ast.unparse(node)


def _signature(args: ast.arguments, returns: ast.expr | None) -> str:
    rendered = f"({ast.unparse(args)})"
    return rendered if returns is None else f"{rendered} -> {ast.unparse(returns)}"


def _test_usage(
    tree: ast.Module, src_map: Mapping[str, str]
) -> tuple[set[str], set[tuple[str, str]], set[str]]:
    """Return the imported modules, directly imported names and referenced identifiers."""
    modules: set[str] = set()
    names: set[tuple[str, str]] = set()
    refs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for alias in node.names:
                submodule = f"{node.module}.{alias.name}"
                if alias.name == "*":
                    modules.add(node.module)
                elif submodule in src_map:
                    modules.add(submodule)
                else:
                    names.add((node.module, alias.name))
        elif isinstance(node, ast.Name):
            refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            refs.add(node.attr)
    return modules, names, refs


def _covers(usage: tuple[set[str], set[tuple[str, str]], set[str]], symbol: PublicSymbol) -> bool:
    modules, names, refs = usage
    return (symbol.module, symbol.name) in names or (symbol.module in modules and symbol.name in refs)


def _signature_test(symbol: PublicSymbol) -> str:
    target = f"subject.{symbol.name}"
    lines = [f"def test_{symbol.name}_signature():"]
    if symbol.signature is None:
        lines.append(f"    assert inspect.isclass({target})")
        return "\n".join(lines)
    lines.append(f"    # Pinned: {symbol.name}{symbol.signature}")
    if symbol.kind == ASYNC_FUNCTION:
        lines.append(f"    assert inspect.iscoroutinefunction({target})")
    lines.append(f"    params = [(p.name, p.kind.name) for p in inspect.signature({target}).parameters.values()]")
    if symbol.params:
        lines.append("    assert params == [")
        lines.extend(f"        {(param.name, param.kind)!r}," for param in symbol.params)
        lines.append("    ]")
    else:
        lines.append("    assert params == []")
    return "\n".join(lines)


def _boundary_test(symbol: PublicSymbol) -> str:
    call = f"subject.{symbol.name}(*args, **kwargs)"
    if symbol.kind == ASYNC_FUNCTION:
        call = f"asyncio.run({call})"
    cases = [f"        ({_tuple(args)}, {_dict(kwargs)}, ...)," for args, kwargs in _boundary_cases(symbol.params)]
    return "\n".join(
        [
            '@pytest.mark.skip(reason="characterization stub: record the observed results first")',
            "@pytest.mark.parametrize(",
            '    ("args", "kwargs", "expected"),',
            "    [",
            *cases,
            "    ],",
            ")",
            f"def test_{symbol.name}_boundary_inputs(args, kwargs, expected):",
            f"    assert {call} == expected",
        ]
    )


def _boundary_cases(params: tuple[ParamSpec, ...]) -> list[tuple[list[str], list[tuple[str, str]]]]:
    """Return ``(positional literals, keyword literals)`` per case, one parameter varied at a time."""
    required = [param for param in params if param.required]
    candidates = [boundary_values(param.annotation) for param in required]
    baseline = [values[0] for values in candidates]
    rows = [baseline]
    for index, values in enumerate(candidates):
        for value in values[1:]:
            rows.append([*baseline[:index], value, *baseline[index + 1 :]])
    cases = []
    for row in rows:
        args = [value for param, value in zip(required, row) if param.kind != "KEYWORD_ONLY"]
        kwargs = [(param.name, value) for param, value in zip(required, row) if param.kind == "KEYWORD_ONLY"]
        cases.append((args, kwargs))
    return cases


def _tuple(values: list[str]) -> str:
    if len(values) == 1:
        return f"({values[0]},)"
    return f"({', '.join(values)})"


def _dict(items: list[tuple[str, str]]) -> str:
    return "{" + ", ".join(f"{name!r}: {value}" for name, value in items) + "}"
