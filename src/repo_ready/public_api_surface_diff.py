"""AST-based comparator for the public API surface of a Python module.

Pure standard library.  :func:`diff_public_api` parses two versions of a
module source (the base and the candidate) with :mod:`ast`, never importing
or executing them, and reports breaking changes for a public repo:

- ``removed_function`` / ``removed_class`` / ``removed_method`` / ``removed_name``;
- ``parameter_removed``: a parameter that callers could pass is gone;
- ``parameter_added_required``: a new parameter without a default;
- ``default_removed``: a parameter that had a default became required;
- ``default_changed``: the literal default value differs;
- ``all_export_removed``: a name listed in the old ``__all__`` is gone from it;
- ``all_export_undefined``: the new ``__all__`` lists a name the module does
  not define (``from m import *`` and attribute access would break);
- ``all_dynamic``: ``__all__`` stopped being a static list of strings.

Public means: listed in ``__all__`` when that is a static list or tuple of
strings, otherwise any top-level name not starting with an underscore.
Methods are public when the method name is public (dunder methods other than
``__init__`` and ``__call__`` are ignored).  Findings are sorted, so output
is deterministic.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass, field

_KEPT_DUNDERS = {"__init__", "__call__"}


@dataclass(frozen=True)
class ApiFinding:
    kind: str
    symbol: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "symbol": self.symbol, "message": self.message}


@dataclass(frozen=True)
class ApiDiffReport:
    findings: tuple[ApiFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "findings": [f.to_dict() for f in self.findings]}


@dataclass
class _Param:
    name: str
    kind: str  # posonly, normal, kwonly, vararg, varkw
    default: str | None  # None means no default; otherwise source text


@dataclass
class _Module:
    defs: dict[str, tuple[str, list[_Param] | None, dict[str, list[_Param]]]]
    all_names: list[str] | None
    all_dynamic: bool
    defined: set[str]


def _params(args: ast.arguments) -> list[_Param]:
    out: list[_Param] = []
    pos = list(args.posonlyargs) + list(args.args)
    defaults: list[ast.expr | None] = [None] * (len(pos) - len(args.defaults)) + list(args.defaults)
    nposonly = len(args.posonlyargs)
    for i, (a, d) in enumerate(zip(pos, defaults)):
        out.append(_Param(a.arg, "posonly" if i < nposonly else "normal", None if d is None else ast.unparse(d)))
    if args.vararg:
        out.append(_Param(args.vararg.arg, "vararg", None))
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        out.append(_Param(a.arg, "kwonly", None if d is None else ast.unparse(d)))
    if args.kwarg:
        out.append(_Param(args.kwarg.arg, "varkw", None))
    return out


def _static_all(value: ast.expr) -> list[str] | None:
    if isinstance(value, (ast.List, ast.Tuple)):
        names: list[str] = []
        for elt in value.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                names.append(elt.value)
            else:
                return None
        return names
    return None


def _targets(node: ast.stmt) -> Iterable[str]:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name):
                yield t.id
            elif isinstance(t, (ast.Tuple, ast.List)):
                for e in t.elts:
                    if isinstance(e, ast.Name):
                        yield e.id
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
        yield node.target.id


def _scan(source: str, filename: str) -> _Module:
    tree = ast.parse(source, filename=filename)
    defs: dict[str, tuple[str, list[_Param] | None, dict[str, list[_Param]]]] = {}
    defined: set[str] = set()
    all_names: list[str] | None = None
    all_dynamic = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs[node.name] = ("function", _params(node.args), {})
            defined.add(node.name)
        elif isinstance(node, ast.ClassDef):
            methods: dict[str, list[_Param]] = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    n = item.name
                    if n in _KEPT_DUNDERS or not n.startswith("_"):
                        methods[n] = _params(item.args)
            defs[node.name] = ("class", None, methods)
            defined.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = (alias.asname or alias.name).split(".")[0]
                if name != "*":
                    defined.add(name)
                    defs.setdefault(name, ("name", None, {}))
        else:
            for name in _targets(node):
                if name == "__all__":
                    value = getattr(node, "value", None)
                    parsed = _static_all(value) if value is not None else None
                    if isinstance(node, ast.AugAssign) and all_names is not None:
                        if parsed is None:
                            all_dynamic = True
                        else:
                            all_names = all_names + parsed
                    elif parsed is not None and not isinstance(node, ast.AugAssign):
                        all_names = parsed
                        all_dynamic = False
                    else:
                        all_dynamic = True
                else:
                    defined.add(name)
                    defs.setdefault(name, ("name", None, {}))
    return _Module(defs, all_names, all_dynamic, defined)


def _public(mod: _Module) -> set[str]:
    if mod.all_names is not None:
        return set(mod.all_names)
    return {n for n in mod.defs if not n.startswith("_")}


def _compare_params(symbol: str, old: list[_Param], new: list[_Param], out: list[ApiFinding]) -> None:
    new_by = {p.name: p for p in new}
    old_names = {p.name for p in old}
    new_has_varkw = any(p.kind == "varkw" for p in new)
    for p in old:
        if p.kind in ("vararg", "varkw"):
            if not any(q.kind == p.kind for q in new):
                star = "*" if p.kind == "vararg" else "**"
                out.append(ApiFinding("parameter_removed", symbol, f"{symbol}: {star}{p.name} was removed"))
            continue
        q = new_by.get(p.name)
        if q is None or q.kind in ("vararg", "varkw"):
            if p.kind == "kwonly" and new_has_varkw:
                continue
            out.append(ApiFinding("parameter_removed", symbol, f"{symbol}: parameter '{p.name}' was removed"))
            continue
        if p.default is not None and q.default is None:
            out.append(ApiFinding("default_removed", symbol, f"{symbol}: parameter '{p.name}' lost its default {p.default}"))
        elif p.default is not None and q.default is not None and p.default != q.default:
            out.append(
                ApiFinding("default_changed", symbol, f"{symbol}: default of '{p.name}' changed from {p.default} to {q.default}")
            )
    for q in new:
        if q.name not in old_names and q.kind not in ("vararg", "varkw") and q.default is None:
            out.append(ApiFinding("parameter_added_required", symbol, f"{symbol}: new required parameter '{q.name}'"))


def diff_public_api(old_source: str, new_source: str) -> ApiDiffReport:
    """Compare two module sources; raises :class:`SyntaxError` on bad input."""
    old = _scan(old_source, "<old>")
    new = _scan(new_source, "<new>")
    out: list[ApiFinding] = []
    new_public = _public(new)

    for name in sorted(_public(old)):
        if name not in old.defs:
            continue
        kind, params, methods = old.defs[name]
        if name not in new.defs or name not in new_public:
            if name in new.defs and old.all_names is not None and new.all_names is not None:
                continue  # reported as all_export_removed below
            label = {"function": "removed_function", "class": "removed_class"}.get(kind, "removed_name")
            out.append(ApiFinding(label, name, f"{kind} '{name}' was removed from the public API"))
            continue
        nkind, nparams, nmethods = new.defs[name]
        if kind == "function" and nkind == "function" and params is not None and nparams is not None:
            _compare_params(name, params, nparams, out)
        elif kind == "function":
            out.append(ApiFinding("removed_function", name, f"function '{name}' is no longer a function"))
        elif kind == "class" and nkind == "class":
            for m in sorted(methods):
                sym = f"{name}.{m}"
                if m not in nmethods:
                    out.append(ApiFinding("removed_method", sym, f"method '{sym}' was removed"))
                else:
                    _compare_params(sym, methods[m], nmethods[m], out)
        elif kind == "class":
            out.append(ApiFinding("removed_class", name, f"class '{name}' is no longer a class"))

    if old.all_names is not None and new.all_names is not None:
        for name in sorted(set(old.all_names) - set(new.all_names)):
            out.append(ApiFinding("all_export_removed", name, f"'{name}' was removed from __all__"))
    elif old.all_names is not None and new.all_dynamic:
        out.append(ApiFinding("all_dynamic", "__all__", "__all__ is no longer a static list of strings"))
    elif old.all_names is not None:
        out.append(ApiFinding("all_export_removed", "__all__", "__all__ was removed"))
    if new.all_names is not None:
        for name in sorted(set(new.all_names) - new.defined):
            out.append(ApiFinding("all_export_undefined", name, f"__all__ lists '{name}' which is not defined"))

    out.sort(key=lambda f: (f.kind, f.symbol, f.message))
    return ApiDiffReport(tuple(out))
