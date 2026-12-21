"""Static detector for circular dependencies between pytest fixtures.

``lint_fixture_cycles(sources)`` parses the *signatures* (never the bodies)
of the functions in the given source files and reports every circular chain of
fixture requests.  Nothing is imported, executed or read from disk: the caller
passes a ``path -> source text`` mapping, and the result depends only on that
mapping.  Files are typically ``conftest.py`` modules and ``test_*.py`` /
``*_test.py`` test modules, but any Python source is accepted.  Names are
resolved across the whole mapping, so a cycle spanning two files is found the
same way as a cycle inside one file.

Recognition
-----------
A fixture is a function decorated with pytest's fixture decorator: the bare
``fixture`` name, an attribute of a pytest module (``pytest.fixture``,
``pytest_asyncio.fixture``, or a further dotted form such as
``pytest.fixture.fixture``), used bare, called (for example with ``scope=``,
``params=`` or ``name=``), or parenthesised, including through an import
alias such as ``from pytest import fixture as fx`` and a simple module alias
such as ``import pytest as pt`` or ``pt = pytest``.  A decorator on an
``async`` function counts too.  The fixture name is the ``name=`` keyword when
it is a non-blank string literal, otherwise the function name.

A fixture *requests* the other parameters of its signature, using the same
rule as pytest's ``getfuncargnames``: every positional-only,
positional-or-keyword and keyword-only parameter without a default, in
signature order and keyed by parameter name (an annotation such as
``client: Client`` still requests ``client``).  ``*args`` and ``**kwargs``
are never requests, a parameter with any ``=`` default (including ``=...``)
is a plain value and not a request, and a parameter annotated
:data:`NO_FIXTURE` (the bare name ``NoFixture``, a dotted name ending in
``NoFixture`` or the string constant ``"NoFixture"``) opts out explicitly.
When a parameter annotated :data:`NO_FIXTURE` names a fixture visible from
the declaring file, it is reported in :attr:`FixtureLintResult.opt_outs`.
The leading ``self`` and ``cls`` of a method is a receiver, never a request.

A test function is a ``test*`` function that is not decorated as a fixture.
Its parameters are read with the same request rule, so a test that requests a
cycle member directly is reported like a fixture that does.

Visibility
----------
A fixture's dependency edge to a requested name exists when that name is a
fixture visible from the declaring file: a fixture declared in the file
itself, or one declared in an ancestor ``conftest.py`` file of the mapping.
When two files define the same name, the nearest one wins (the file's own
fixture beats a conftest fixture, and a nearer conftest beats a farther one),
matching how pytest collects conftest modules.  A request that does not
resolve to a visible fixture is resolved by pytest at run time and adds no
edge, so a request cannot borrow a fixture that lives only in a sibling
directory's ``conftest.py`` or in another test module.  A test function
requests the fixtures visible to its own file.

Two files that define the same fixture name are each their own visible
fixture; a request inside either file resolves to that file's declaration.

Result
------
Only circular parts are reported.  A cycle is a strongly connected component
of the fixture graph that contains two or more fixtures, or a single fixture
that requests itself.  :class:`FixtureLintResult` carries:

- ``fixtures``: every fixture and test-function declaration, sorted by
  ``(name, path, line)``; ``fixture_names`` is the sorted tuple of fixture
  names (test functions excluded);
- ``cycles``: one :class:`FixtureCycle` per component with its sorted fixture
  names and its sorted ``(requester, dependency)`` edges inside the component
  (a self-request is the ``(name, name)`` pair);
- ``participants``: the sorted names of every fixture that sits in a cycle;
- ``usages``: sorted :class:`FixtureUsage` entries, one per (function, cycle)
  pair, for every fixture taking part in a cycle and for every test function
  (a ``test*`` function that is not a fixture) that requests a cycle member
  directly.  A participating fixture always has at least one entry for its own
  cycle, so every participant is represented.  ``fixture_usages`` and
  ``test_usages`` fold the tuple to one entry per function;
- ``opt_outs``: sorted :class:`FixtureOptOut` entries for parameters annotated
  :data:`NO_FIXTURE` whose name is a fixture;
- ``diagnostics``: :class:`FixtureDiagnostic` entries for sources that cannot
  be parsed and for fixture names declared more than once in one source.  The
  first declaration in source order is kept and later ones are skipped, so the
  rest of the graph is still analysed.  Repeated test-function names are
  allowed and both declarations are kept.

Results never depend on mapping order: equal mappings yield equal results.
Diagnostic messages are built from names and positions only, never from
source text.

Errors
------
``TypeError`` is raised for a non-mapping argument or a non-string path or
source, and ``ValueError`` for a key that is not a normalized
repository-relative POSIX path (blank, absolute, backslashed, containing
``.``/``..``/empty segments, a trailing slash, or NUL).
"""

from __future__ import annotations

import ast
import posixpath
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DUPLICATE_FIXTURE",
    "NO_FIXTURE",
    "PARSE_ERROR",
    "FixtureCycle",
    "FixtureDeclaration",
    "FixtureDiagnostic",
    "FixtureLintResult",
    "FixtureOptOut",
    "FixtureUsage",
    "lint_fixture_cycles",
]

#: Parameter annotation that opts a parameter out of fixture injection.
NO_FIXTURE = "NoFixture"

#: Diagnostic kind for a source that cannot be parsed.
PARSE_ERROR = "parse-error"

#: Diagnostic kind for a fixture name declared more than once in one source.
DUPLICATE_FIXTURE = "duplicate-fixture"

_FIXTURE_DECORATOR = "fixture"
_PYTEST_MODULES = frozenset({"pytest", "pytest_asyncio"})
_FIXTURE_ATTRS = frozenset({"fixture", "yield_fixture"})
_SELF_NAMES = frozenset({"self", "cls"})
_TEST_PREFIX = "test"


@dataclass(frozen=True)
class FixtureDeclaration:
    """One fixture or test function found in a source.

    ``name`` is the fixture name (the ``name=`` keyword when it is a string
    literal, else the function name) or the test function name, and ``line``
    is the 1-based line of the ``def``.  ``dependencies`` lists the requested
    parameters in signature order without duplicates.  ``is_test`` is true
    for a test function and false for a fixture.
    """

    path: str
    line: int
    name: str
    dependencies: tuple[str, ...] = ()
    is_test: bool = False


@dataclass(frozen=True)
class FixtureDiagnostic:
    """A source problem reported instead of raised.

    ``kind`` is :data:`PARSE_ERROR` or :data:`DUPLICATE_FIXTURE`; ``path`` and
    ``line`` locate it (line ``1`` when a parse failure reports none) and
    ``message`` describes it.
    """

    kind: str
    path: str
    line: int
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the diagnostic."""
        return {"kind": self.kind, "path": self.path, "line": self.line, "message": self.message}


@dataclass(frozen=True)
class FixtureCycle:
    """One strongly connected component of fixtures that depends on itself.

    ``fixtures`` is the sorted tuple of fixture names in the component and
    ``edges`` the sorted ``(requester, dependency)`` pairs inside it; a
    self-request is the ``(name, name)`` pair.
    """

    fixtures: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the cycle."""
        return {"fixtures": list(self.fixtures), "edges": [list(edge) for edge in self.edges]}


@dataclass(frozen=True)
class FixtureUsage:
    """A fixture or test function that requests a cycle member.

    ``kind`` is ``"fixture"`` or ``"test"``, ``name`` the fixture or test
    name, ``dependencies`` the sorted cycle members it requests directly,
    ``cycle`` the sorted fixture names of the cycle involved, ``path`` and
    ``line`` the declaring file and line, and ``message`` a fixed description.
    """

    kind: str
    name: str
    path: str
    line: int
    dependencies: tuple[str, ...]
    cycle: tuple[str, ...]
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the usage."""
        return {
            "kind": self.kind,
            "name": self.name,
            "path": self.path,
            "line": self.line,
            "dependencies": list(self.dependencies),
            "cycle": list(self.cycle),
            "message": self.message,
        }


@dataclass(frozen=True)
class FixtureOptOut:
    """A parameter annotated :data:`NO_FIXTURE` whose name is a fixture."""

    fixture: str
    path: str
    line: int
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the opt-out."""
        return {
            "fixture": self.fixture,
            "path": self.path,
            "line": self.line,
            "message": self.message,
        }


@dataclass(frozen=True)
class FixtureLintResult:
    """Fixtures, cycles, usages, opt-outs and diagnostics of a source mapping."""

    sources: tuple[str, ...] = ()
    fixtures: tuple[FixtureDeclaration, ...] = ()
    fixture_names: tuple[str, ...] = ()
    cycles: tuple[FixtureCycle, ...] = ()
    participants: tuple[str, ...] = ()
    usages: tuple[FixtureUsage, ...] = ()
    opt_outs: tuple[FixtureOptOut, ...] = ()
    diagnostics: tuple[FixtureDiagnostic, ...] = ()

    @property
    def ok(self) -> bool:
        """Return ``True`` when no cycle and no diagnostic was found."""
        return not self.cycles and not self.diagnostics

    @property
    def fixture_usages(self) -> tuple[FixtureUsage, ...]:
        """Return one usage entry per fixture that requests a cycle member."""
        return _one_per_function(self.usages, "fixture")

    @property
    def test_usages(self) -> tuple[FixtureUsage, ...]:
        """Return one usage entry per test function that requests a cycle member."""
        return _one_per_function(self.usages, "test")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the result."""
        return {
            "sources": list(self.sources),
            "fixtures": [
                {
                    "path": fixture.path,
                    "line": fixture.line,
                    "name": fixture.name,
                    "dependencies": list(fixture.dependencies),
                    "is_test": fixture.is_test,
                }
                for fixture in self.fixtures
            ],
            "fixture_names": list(self.fixture_names),
            "cycles": [cycle.to_dict() for cycle in self.cycles],
            "participants": list(self.participants),
            "usages": [usage.to_dict() for usage in self.usages],
            "opt_outs": [opt_out.to_dict() for opt_out in self.opt_outs],
            "diagnostics": [diagnostic.to_dict() for diagnostic in self.diagnostics],
        }


def lint_fixture_cycles(sources: Mapping[str, str]) -> FixtureLintResult:
    """Return the fixture cycles found in the ``path -> source`` mapping.

    Raises ``TypeError`` for a non-mapping argument or a non-string path or
    source, and ``ValueError`` for a key that is not a normalized
    repository-relative POSIX path.
    """
    checked = _validate_sources(sources)
    parsed = [_parse_source(path, checked[path]) for path in sorted(checked)]

    declarations: list[FixtureDeclaration] = []
    diagnostics: list[FixtureDiagnostic] = []
    opt_outs: list[FixtureOptOut] = []
    for source in parsed:
        diagnostics.extend(source.diagnostics)
        opt_outs.extend(source.opt_outs)
        declarations.extend(source.fixtures)
        declarations.extend(source.tests)

    visible_by_file = _visible_fixtures(parsed)
    graph = _dependency_graph(parsed, visible_by_file)
    components = _find_components(graph)
    cycles = tuple(
        FixtureCycle(
            fixtures=tuple(sorted({name for name, _ in component})),
            edges=_cycle_edges(graph, component),
        )
        for component in components
    )
    participants = tuple(sorted({name for cycle in cycles for name in cycle.fixtures}))
    usages = _collect_usages(declarations, visible_by_file, graph, components)
    reported_opt_outs = tuple(
        sorted(
            {
                opt_out
                for opt_out in opt_outs
                if opt_out.fixture in visible_by_file.get(opt_out.path, {})
            },
            key=lambda item: (item.path, item.line, item.fixture),
        )
    )

    return FixtureLintResult(
        sources=tuple(sorted(checked)),
        fixtures=tuple(sorted(declarations, key=lambda item: (item.name, item.path, item.line))),
        fixture_names=tuple(sorted({item.name for item in declarations if not item.is_test})),
        cycles=cycles,
        participants=participants,
        usages=usages,
        opt_outs=reported_opt_outs,
        diagnostics=tuple(
            sorted(set(diagnostics), key=lambda item: (item.path, item.line, item.kind))
        ),
    )


@dataclass(frozen=True)
class _ParsedSource:
    """The declarations of one source together with its diagnostics."""

    path: str
    fixtures: tuple[FixtureDeclaration, ...] = ()
    tests: tuple[FixtureDeclaration, ...] = ()
    diagnostics: tuple[FixtureDiagnostic, ...] = ()
    opt_outs: tuple[FixtureOptOut, ...] = ()


def _validate_sources(sources: object) -> dict[str, str]:
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of path to source text")
    checked: dict[str, str] = {}
    for path, source in sources.items():
        if not isinstance(path, str):
            raise TypeError("source paths must be strings")
        if not isinstance(source, str):
            raise TypeError("source for a path must be a string")
        _validate_path(path)
        checked[path] = source
    return checked


def _validate_path(path: str) -> None:
    if not path.strip():
        raise ValueError("source path must not be blank")
    if "\\" in path:
        raise ValueError(f"source path must be a POSIX path: {path!r}")
    if path.startswith("/"):
        raise ValueError(f"source path must be relative: {path!r}")
    if "\0" in path:
        raise ValueError(f"source path must not contain NUL: {path!r}")
    if ".." in path.split("/"):
        raise ValueError(f"source path must not contain '..': {path!r}")
    if any(segment in ("", ".") for segment in path.split("/")):
        raise ValueError(f"source path must be normalized: {path!r}")
    if posixpath.normpath(path) != path:
        raise ValueError(f"source path must be normalized: {path!r}")


def _parse_source(path: str, source: str) -> _ParsedSource:
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError, RecursionError) as exc:
        line = getattr(exc, "lineno", None)
        if not isinstance(line, int) or line < 1:
            line = 1
        detail = getattr(exc, "msg", None) or str(exc) or "invalid syntax"
        diagnostic = FixtureDiagnostic(
            kind=PARSE_ERROR,
            path=path,
            line=line,
            message=f"could not parse source at line {line}: {detail}",
        )
        return _ParsedSource(path=path, diagnostics=(diagnostic,))

    bindings = _DecoratorBindings(tree)
    fixtures: list[FixtureDeclaration] = []
    tests: list[FixtureDeclaration] = []
    diagnostics: list[FixtureDiagnostic] = []
    opt_outs: list[FixtureOptOut] = []
    declared: dict[str, int] = {}

    for node in _function_nodes(tree.body):
        fixture = bindings.is_fixture_decorated(node)
        if fixture:
            name = bindings.fixture_name(node)
        else:
            name = node.name
            if not name.startswith(_TEST_PREFIX):
                continue
        requests, opted_out = _requests(node)
        for parameter in sorted(set(opted_out)):
            opt_outs.append(
                FixtureOptOut(
                    fixture=parameter,
                    path=path,
                    line=node.lineno,
                    message=(
                        f"{'fixture' if fixture else 'test'} {name!r} opts out of "
                        f"fixture {parameter!r} with the {NO_FIXTURE} annotation"
                    ),
                )
            )
        if fixture and name in declared:
            diagnostics.append(
                FixtureDiagnostic(
                    kind=DUPLICATE_FIXTURE,
                    path=path,
                    line=node.lineno,
                    message=(
                        f"fixture {name!r} is declared more than once in this source "
                        f"(first on line {declared[name]})"
                    ),
                )
            )
            continue
        declaration = FixtureDeclaration(
            path=path,
            line=node.lineno,
            name=name,
            dependencies=requests,
            is_test=not fixture,
        )
        if fixture:
            declared[name] = node.lineno
            fixtures.append(declaration)
        else:
            tests.append(declaration)

    return _ParsedSource(
        path=path,
        fixtures=tuple(fixtures),
        tests=tuple(tests),
        diagnostics=tuple(diagnostics),
        opt_outs=tuple(opt_outs),
    )


class _DecoratorBindings:
    """Resolve fixture decorators and fixture names for one parsed source."""

    def __init__(self, tree: ast.Module) -> None:
        self.modules: set[str] = set(_PYTEST_MODULES)
        self.fixture_names: set[str] = {_FIXTURE_DECORATOR}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in _PYTEST_MODULES:
                        self.modules.add(alias.asname or alias.name.split(".")[0])
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module in _PYTEST_MODULES
            ):
                for alias in node.names:
                    if alias.name in _FIXTURE_ATTRS:
                        self.fixture_names.add(alias.asname or alias.name)
        self._collect_aliases(tree)

    def _collect_aliases(self, tree: ast.Module) -> None:
        """Follow simple aliases: ``pt = pytest``, ``fx = pytest.fixture``."""
        for _ in range(2):
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign):
                    continue
                targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
                if isinstance(node.value, ast.Name):
                    if node.value.id in self.modules:
                        self.modules.update(targets)
                elif isinstance(node.value, ast.Attribute):
                    if (
                        isinstance(node.value.value, ast.Name)
                        and node.value.value.id in self.modules
                        and node.value.attr in _FIXTURE_ATTRS
                    ):
                        self.fixture_names.update(targets)

    def is_fixture_decorated(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        return any(self._is_fixture_expr(decorator) for decorator in node.decorator_list)

    def fixture_call(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.Call | None:
        for decorator in node.decorator_list:
            if self._is_fixture_expr(decorator):
                return decorator if isinstance(decorator, ast.Call) else None
        return None

    def _is_fixture_expr(self, expr: ast.expr) -> bool:
        target = expr.func if isinstance(expr, ast.Call) else expr
        while isinstance(target, ast.Call):
            target = target.func
        if isinstance(target, ast.Name):
            return target.id in self.fixture_names
        if isinstance(target, ast.Attribute):
            root = target
            while isinstance(root, ast.Attribute):
                root = root.value
            return (
                isinstance(root, ast.Name)
                and root.id in self.modules
                and target.attr in _FIXTURE_ATTRS
            )
        return False

    def fixture_name(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        call = self.fixture_call(node)
        if call is not None:
            for keyword in call.keywords:
                if keyword.arg != "name":
                    continue
                value = keyword.value
                if (
                    isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                    and value.value.strip()
                ):
                    return value.value
        return node.name


def _requests(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(requested names, opted-out names)`` for one signature.

    Requests follow pytest's ``getfuncargnames`` rule: every positional-only,
    positional-or-keyword and keyword-only parameter without a default, in
    signature order.  The leading ``self``/``cls`` receiver of a method is
    never a request, and a parameter annotated :data:`NO_FIXTURE` opts out.
    Variadic ``*args`` and ``**kwargs`` are ignored.
    """
    arguments = node.args
    positional = [*arguments.posonlyargs, *arguments.args]
    ordered = [*positional, *arguments.kwonlyargs]
    with_default = {arg.arg for arg in positional[len(positional) - len(arguments.defaults) :]}
    with_default.update(
        arg.arg
        for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults)
        if default is not None
    )
    opted_out = {arg.arg for arg in ordered if _is_opt_out_annotation(arg.annotation)}
    requests: list[str] = []
    for index, arg in enumerate(ordered):
        name = arg.arg
        if index == 0 and name in _SELF_NAMES:
            continue
        if name in with_default or name in opted_out:
            continue
        if name not in requests:
            requests.append(name)
    return tuple(requests), tuple(arg.arg for arg in ordered if arg.arg in opted_out)


def _is_opt_out_annotation(annotation: ast.expr | None) -> bool:
    if annotation is None:
        return False
    if isinstance(annotation, ast.Name):
        return annotation.id == NO_FIXTURE
    if isinstance(annotation, ast.Constant):
        return annotation.value == NO_FIXTURE
    if isinstance(annotation, ast.Attribute):
        return annotation.attr == NO_FIXTURE
    return False


def _function_nodes(body: list[ast.stmt]) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return every function definition under ``body`` in source order.

    Nested functions, methods, and functions inside ``if``/``try``/``with``/
    ``match`` blocks are all included.
    """
    found = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return sorted(found, key=lambda node: (node.lineno, node.col_offset))


_Node = tuple[str, str]


def _ancestor_conftests(path: str, conftest_paths: set[str]) -> list[str]:
    """Return the visible ``conftest.py`` paths of ``path``, nearest first.

    A ``conftest.py`` sees itself and its ancestor conftests; any other file
    sees the conftests of its own directory and its ancestors.  Only files of
    the mapping are returned, so visibility depends on nothing but the mapping.
    """
    candidates: list[str] = []
    directory = posixpath.dirname(path)
    while True:
        candidate = posixpath.join(directory, "conftest.py") if directory else "conftest.py"
        if candidate in conftest_paths:
            candidates.append(candidate)
        if not directory:
            break
        directory = posixpath.dirname(directory)
    return candidates


def _visible_fixtures(parsed: list[_ParsedSource]) -> dict[str, dict[str, str]]:
    """Return ``{path: {fixture name: declaring path}}`` for every source.

    A file sees its own fixtures first, then the fixtures of the nearest
    ancestor ``conftest.py`` that defines each remaining name.  A conftest
    therefore shadows the same fixture name from an ancestor conftest, and a
    file's own fixture shadows every conftest fixture of that name.
    """
    conftest_names = {
        source.path: {declaration.name: source.path for declaration in source.fixtures}
        for source in parsed
        if posixpath.basename(source.path) == "conftest.py"
    }
    conftest_paths = set(conftest_names)
    visible_by_file: dict[str, dict[str, str]] = {}
    for source in parsed:
        visible: dict[str, str] = {}
        for declaration in source.fixtures:
            visible.setdefault(declaration.name, source.path)
        for conftest in _ancestor_conftests(source.path, conftest_paths):
            for name in conftest_names[conftest]:
                visible.setdefault(name, conftest)
        visible_by_file[source.path] = visible
    return visible_by_file


def _dependency_graph(
    parsed: list[_ParsedSource], visible_by_file: dict[str, dict[str, str]]
) -> dict[_Node, tuple[_Node, ...]]:
    """Return ``{(fixture name, declaring path): dependency nodes}``.

    A request resolves to the fixture node visible from the declaring file: a
    fixture of the file itself, or the nearest ancestor ``conftest.py``
    fixture of that name.  Requests that do not resolve to a visible fixture
    are run-time concerns and add no edge.
    """
    graph: dict[_Node, tuple[_Node, ...]] = {}
    for source in parsed:
        visible = visible_by_file[source.path]
        for declaration in source.fixtures:
            dependencies: list[_Node] = []
            for name in declaration.dependencies:
                declared_at = visible.get(name)
                if declared_at is None:
                    continue
                node = (name, declared_at)
                if node not in dependencies:
                    dependencies.append(node)
            graph[(declaration.name, source.path)] = tuple(dependencies)
    return graph


def _find_components(
    graph: dict[_Node, tuple[_Node, ...]],
) -> tuple[tuple[_Node, ...], ...]:
    """Return the cyclic strongly connected components of ``graph``, sorted.

    A component is cyclic when it holds two or more fixture nodes or a single
    node that depends on itself.  Iterative Tarjan traversal, so deep chains
    do not exhaust the interpreter stack.  Each component is a sorted tuple
    of ``(fixture name, declaring path)`` nodes.
    """
    index: dict[_Node, int] = {}
    lowlink: dict[_Node, int] = {}
    stack: list[_Node] = []
    on_stack: set[_Node] = set()
    components: list[tuple[_Node, ...]] = []
    counter = 0

    for start in sorted(graph):
        if start in index:
            continue
        work: list[tuple[_Node, int]] = [(start, 0)]
        index[start] = lowlink[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, position = work[-1]
            neighbours = graph[node]
            if position < len(neighbours):
                work[-1] = (node, position + 1)
                neighbour = neighbours[position]
                if neighbour not in graph:
                    continue
                if neighbour not in index:
                    index[neighbour] = lowlink[neighbour] = counter
                    counter += 1
                    stack.append(neighbour)
                    on_stack.add(neighbour)
                    work.append((neighbour, 0))
                elif neighbour in on_stack:
                    lowlink[node] = min(lowlink[node], index[neighbour])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                component: list[_Node] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in graph[node]:
                    components.append(tuple(sorted(component)))
    return tuple(sorted(components, key=_component_sort_key))


def _component_sort_key(component: tuple[_Node, ...]) -> tuple[tuple[str, ...], tuple[_Node, ...]]:
    return (tuple(sorted({name for name, _ in component})), component)


def _cycle_edges(
    graph: dict[_Node, tuple[_Node, ...]], component: tuple[_Node, ...]
) -> tuple[tuple[str, str], ...]:
    """Return the sorted ``(requester, dependency)`` name edges inside ``component``."""
    nodes = set(component)
    edges = {
        (requester[0], dependency[0])
        for requester in component
        for dependency in graph.get(requester, ())
        if dependency in nodes
    }
    return tuple(sorted(edges))


def _resolved_dependencies(
    declaration: FixtureDeclaration,
    visible: dict[str, str],
) -> tuple[_Node, ...]:
    """Return the fixture nodes a declaration's requests resolve to, in order."""
    resolved: list[_Node] = []
    for name in declaration.dependencies:
        declared_at = visible.get(name)
        if declared_at is None:
            continue
        node = (name, declared_at)
        if node not in resolved:
            resolved.append(node)
    return tuple(resolved)


def _collect_usages(
    declarations: list[FixtureDeclaration],
    visible_by_file: dict[str, dict[str, str]],
    graph: dict[_Node, tuple[_Node, ...]],
    components: tuple[tuple[_Node, ...], ...],
) -> tuple[FixtureUsage, ...]:
    """Return the sorted usage entries for the fixtures in the cycles.

    A usage names the fixture or test and the cycle members it requests
    directly, resolved to the declaring files so a shadowed fixture of the
    same name in another file is not mistaken for a cycle member.
    """
    cycle_nodes = [set(component) for component in components]
    cycle_names = [
        tuple(sorted({name for name, _ in component})) for component in components
    ]
    usages: list[FixtureUsage] = []
    for declaration in declarations:
        visible = visible_by_file[declaration.path]
        node = (declaration.name, declaration.path)
        if not declaration.is_test and not any(node in nodes for nodes in cycle_nodes):
            continue
        resolved = _resolved_dependencies(declaration, visible)
        for nodes, names in zip(cycle_nodes, cycle_names):
            shared = tuple(
                sorted({name for name, path in resolved if (name, path) in nodes})
            )
            if not shared:
                continue
            if declaration.is_test:
                kind, scope = "test", "from"
            else:
                kind, scope = "fixture", "in"
            usages.append(
                FixtureUsage(
                    kind=kind,
                    name=declaration.name,
                    path=declaration.path,
                    line=declaration.line,
                    dependencies=shared,
                    cycle=names,
                    message=(
                        f"{kind} {declaration.name!r} requests {_join_names(shared)} "
                        f"{scope} the fixture cycle {', '.join(names)}"
                    ),
                )
            )
    return tuple(
        sorted(
            usages,
            key=lambda usage: (usage.path, usage.line, usage.kind, usage.name, usage.cycle),
        )
    )


def _one_per_function(usages: tuple[FixtureUsage, ...], kind: str) -> tuple[FixtureUsage, ...]:
    chosen: dict[tuple[str, str, int, str], FixtureUsage] = {}
    for usage in usages:
        if usage.kind == kind:
            chosen.setdefault((usage.path, usage.name, usage.line, usage.kind), usage)
    return tuple(chosen.values())


def _join_names(names: tuple[str, ...]) -> str:
    quoted = [repr(name) for name in names]
    if len(quoted) == 1:
        return quoted[0]
    if len(quoted) == 2:
        return f"{quoted[0]} and {quoted[1]}"
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"
