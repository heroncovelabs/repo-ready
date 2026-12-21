"""Static inventory of FastAPI / APIRouter HTTP endpoints from Python source.

``extract_routes_from_source`` parses one module with :mod:`ast` and
``build_route_inventory`` does the same for a mapping of repository-relative
paths to file contents.  Nothing is imported or executed, only the Python
standard library is used, and results depend solely on the supplied text, so
the inventory is identical for a public repo, a private repo or a Graded
review snapshot.

Recognised registrations
------------------------
* Decorators ``@<receiver>.<method>(path, ...)`` where ``<method>`` is one of
  ``get``, ``post``, ``put``, ``patch``, ``delete``, ``head``, ``options`` or
  ``trace``; ``@<receiver>.websocket(path)`` (method ``WEBSOCKET``); and
  ``@<receiver>.api_route(path, methods=[...])`` (``GET`` when ``methods`` is
  omitted, as in FastAPI).
* Calls ``<receiver>.add_api_route(path, endpoint, methods=[...])`` and
  ``<receiver>.add_api_websocket_route(path, endpoint)``.

``<receiver>`` is any plain or dotted name (``app``, ``router``,
``api.router``).  The path may be passed positionally or as ``path=`` and
must be a string literal; a literal that neither is empty nor starts with
``/`` is not an HTTP route (``@cache.get("key")``) and is ignored.

The handler symbol is the decorated function's qualified name within the
module (``Controller.list_items`` for a method) or, for ``add_api_route``,
the dotted name passed as ``endpoint``.  When the receiver is bound in the
same module to ``APIRouter(prefix="...")`` the prefix is prepended to form
the full ``path``; ``route_path`` always keeps the path as written.

Issues
------
Constructs that look like registrations but cannot be resolved statically
(a non-literal path, prefix or ``methods`` value, an unknown or empty method
list, a non-name endpoint), source that is not valid Python and bytes that
are not UTF-8 are reported as :class:`ExtractionIssue` entries instead of
raising, so one bad file never hides the rest of the inventory.

Errors
------
``TypeError`` for a non-string source or file name, a non-mapping ``files``,
non-string paths and content that is neither ``str`` nor ``bytes``.
``ValueError`` for an empty file name.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "HTTP_METHODS",
    "WEBSOCKET",
    "ExtractionIssue",
    "RouteEntry",
    "RouteInventory",
    "build_route_inventory",
    "extract_routes_from_source",
    "render_route_inventory_markdown",
]

HTTP_METHODS: tuple[str, ...] = (
    "GET",
    "POST",
    "PUT",
    "PATCH",
    "DELETE",
    "HEAD",
    "OPTIONS",
    "TRACE",
)
WEBSOCKET = "WEBSOCKET"

_METHOD_RANK: dict[str, int] = {
    method: rank for rank, method in enumerate((*HTTP_METHODS, WEBSOCKET))
}
_ROUTER_FACTORIES = frozenset({"FastAPI", "APIRouter"})
_PYTHON_SUFFIXES = (".py", ".pyi")
_SIGNATURE = "Prepared by The Ormas team."


@dataclass(frozen=True)
class RouteEntry:
    """One endpoint: an HTTP (or WebSocket) method bound to a path and handler."""

    file: str
    line: int
    method: str
    path: str
    route_path: str
    handler: str
    receiver: str


@dataclass(frozen=True)
class ExtractionIssue:
    """A registration-like construct or file that could not be read statically."""

    file: str
    line: int
    message: str


@dataclass(frozen=True)
class RouteInventory:
    """Sorted routes and issues gathered from one or more modules."""

    routes: tuple[RouteEntry, ...]
    issues: tuple[ExtractionIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready view with a per-method route count summary."""
        counts = Counter(route.method for route in self.routes)
        return {
            "routes": [asdict(route) for route in self.routes],
            "issues": [asdict(issue) for issue in self.issues],
            "summary": {
                "route_count": len(self.routes),
                "issue_count": len(self.issues),
                "methods": {
                    method: counts[method]
                    for method in sorted(counts, key=_METHOD_RANK.__getitem__)
                },
            },
        }


def _dotted_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return None if base is None else f"{base}.{node.attr}"
    return None


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _argument(call: ast.Call, index: int, name: str) -> ast.expr | None:
    if len(call.args) > index:
        return call.args[index]
    return _keyword(call, name)


def _string_literal(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


class _RouteCollector(ast.NodeVisitor):
    def __init__(self, file: str) -> None:
        self._file = file
        self._scope: list[str] = []
        self._prefixes: dict[str, str] = {}
        self.routes: list[RouteEntry] = []
        self.issues: list[ExtractionIssue] = []

    def collect(self, tree: ast.Module) -> None:
        self._collect_prefixes(tree)
        self.visit(tree)

    def _issue(self, node: ast.AST, message: str) -> None:
        self.issues.append(ExtractionIssue(self._file, getattr(node, "lineno", 0), message))

    def _collect_prefixes(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            if not isinstance(value, ast.Call):
                continue
            factory = _dotted_name(value.func)
            if factory is None or factory.rsplit(".", 1)[-1] not in _ROUTER_FACTORIES:
                continue
            prefix_node = _keyword(value, "prefix")
            prefix = "" if prefix_node is None else _string_literal(prefix_node)
            if prefix is None:
                self._issue(value, "router prefix is not a string literal")
                prefix = ""
            for target in targets:
                name = _dotted_name(target)
                if name is not None:
                    self._prefixes[name] = prefix

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        handler = ".".join([*self._scope, node.name])
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call):
                self._register_decorator(decorator, handler)
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr == "add_api_route":
                self._register_call(node, func, websocket=False)
            elif func.attr == "add_api_websocket_route":
                self._register_call(node, func, websocket=True)
        self.generic_visit(node)

    def _register_decorator(self, decorator: ast.Call, handler: str) -> None:
        if not isinstance(decorator.func, ast.Attribute):
            return
        attr = decorator.func.attr
        if attr == "api_route":
            methods_node = _keyword(decorator, "methods")
        elif attr == "websocket" or (attr.islower() and attr.upper() in HTTP_METHODS):
            methods_node = None
        else:
            return
        receiver = _dotted_name(decorator.func.value)
        if receiver is None:
            return
        route_path = self._route_path(decorator)
        if route_path is None:
            return
        if attr == "websocket":
            methods: tuple[str, ...] | None = (WEBSOCKET,)
        elif attr == "api_route":
            methods = self._methods(decorator, methods_node)
        else:
            methods = (attr.upper(),)
        if methods is not None:
            self._add(decorator, receiver, route_path, methods, handler)

    def _register_call(self, call: ast.Call, func: ast.Attribute, *, websocket: bool) -> None:
        receiver = _dotted_name(func.value)
        if receiver is None:
            return
        route_path = self._route_path(call)
        if route_path is None:
            return
        endpoint = _argument(call, 1, "endpoint")
        handler = None if endpoint is None else _dotted_name(endpoint)
        if handler is None:
            self._issue(call, "route endpoint is not a plain or dotted name")
            return
        if websocket:
            methods: tuple[str, ...] | None = (WEBSOCKET,)
        else:
            methods = self._methods(call, _keyword(call, "methods"))
        if methods is not None:
            self._add(call, receiver, route_path, methods, handler)

    def _route_path(self, call: ast.Call) -> str | None:
        node = _argument(call, 0, "path")
        if node is None:
            self._issue(call, "route registration has no path")
            return None
        route_path = _string_literal(node)
        if route_path is None:
            self._issue(call, "route path is not a string literal")
            return None
        if route_path and not route_path.startswith("/"):
            return None
        return route_path

    def _methods(self, call: ast.Call, node: ast.expr | None) -> tuple[str, ...] | None:
        if node is None:
            return ("GET",)
        if not isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            self._issue(call, "route methods are not a literal list, tuple or set")
            return None
        methods: set[str] = set()
        for element in node.elts:
            method = _string_literal(element)
            if method is None:
                self._issue(call, "route method is not a string literal")
                return None
            if method.upper() not in HTTP_METHODS:
                self._issue(call, f"unknown HTTP method {method!r}")
                return None
            methods.add(method.upper())
        if not methods:
            self._issue(call, "route methods list is empty")
            return None
        return tuple(sorted(methods, key=_METHOD_RANK.__getitem__))

    def _add(
        self,
        call: ast.Call,
        receiver: str,
        route_path: str,
        methods: tuple[str, ...],
        handler: str,
    ) -> None:
        path = self._prefixes.get(receiver, "") + route_path
        for method in methods:
            self.routes.append(
                RouteEntry(self._file, call.lineno, method, path, route_path, handler, receiver)
            )


def _route_key(route: RouteEntry) -> tuple[str, int, str, int, str, str]:
    return (
        route.file,
        route.line,
        route.path,
        _METHOD_RANK[route.method],
        route.handler,
        route.receiver,
    )


def _issue_key(issue: ExtractionIssue) -> tuple[str, int, str]:
    return (issue.file, issue.line, issue.message)


def _collect(source: str, file: str) -> tuple[list[RouteEntry], list[ExtractionIssue]]:
    try:
        tree = ast.parse(source, filename=file)
    except SyntaxError as exc:
        return [], [ExtractionIssue(file, exc.lineno or 0, f"syntax error: {exc.msg}")]
    except ValueError as exc:
        return [], [ExtractionIssue(file, 0, f"unparsable source: {exc}")]
    collector = _RouteCollector(file)
    collector.collect(tree)
    return collector.routes, collector.issues


def _inventory(routes: list[RouteEntry], issues: list[ExtractionIssue]) -> RouteInventory:
    return RouteInventory(
        routes=tuple(sorted(routes, key=_route_key)),
        issues=tuple(sorted(issues, key=_issue_key)),
    )


def extract_routes_from_source(source: str, file: str = "<source>") -> RouteInventory:
    """Return the route inventory of a single module's source text."""
    if not isinstance(source, str):
        raise TypeError("source must be a str")
    if not isinstance(file, str):
        raise TypeError("file must be a str")
    if not file:
        raise ValueError("file must be a non-empty name")
    return _inventory(*_collect(source, file))


def build_route_inventory(files: Mapping[str, str | bytes]) -> RouteInventory:
    """Return the combined route inventory of every ``.py``/``.pyi`` file in ``files``.

    Other paths are skipped.  ``bytes`` content is decoded as UTF-8; content
    that fails to decode is reported as an issue for that file.
    """
    if not isinstance(files, Mapping):
        raise TypeError("files must be a mapping of path to content")
    routes: list[RouteEntry] = []
    issues: list[ExtractionIssue] = []
    for path, content in files.items():
        if not isinstance(path, str):
            raise TypeError("file paths must be str")
        if not isinstance(content, (str, bytes)):
            raise TypeError(f"content of {path!r} must be str or bytes")
        if not path.endswith(_PYTHON_SUFFIXES):
            continue
        if isinstance(content, bytes):
            try:
                content = content.decode("utf-8")
            except UnicodeDecodeError:
                issues.append(ExtractionIssue(path, 0, "content is not valid UTF-8"))
                continue
        file_routes, file_issues = _collect(content, path)
        routes.extend(file_routes)
        issues.extend(file_issues)
    return _inventory(routes, issues)


def _cell(value: str) -> str:
    return value.replace("|", "\\|")


def render_route_inventory_markdown(inventory: RouteInventory) -> str:
    """Render ``inventory`` as a Markdown report with a route table and issues."""
    if not isinstance(inventory, RouteInventory):
        raise TypeError("inventory must be a RouteInventory")
    lines = ["# HTTP route inventory", ""]
    if inventory.routes:
        lines += ["| Method | Path | Handler | Location |", "| --- | --- | --- | --- |"]
        lines += [
            f"| {route.method} | `{_cell(route.path)}` | `{_cell(route.handler)}` "
            f"| {_cell(route.file)}:{route.line} |"
            for route in inventory.routes
        ]
    else:
        lines.append("No HTTP routes found.")
    if inventory.issues:
        lines += ["", "## Issues", ""]
        lines += [
            f"- {_cell(issue.file)}:{issue.line}: {issue.message}" for issue in inventory.issues
        ]
    lines += ["", _SIGNATURE, ""]
    return "\n".join(lines)
