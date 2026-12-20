"""Measure how deep each root package's dependency tree reaches.

``analyzeDependencyTreeDepth(graph)`` inspects an injected dependency graph --
a mapping of package name to the packages it directly depends on, such as the
``imports`` mapping produced by
:func:`repo_ready.dependency_graph.build_internal_import_graph` -- and reports,
for every root package, its maximum dependency depth together with the
deepest chain that reaches that depth.  Nothing is read from disk, imported or
executed: the result depends only on the supplied graph.

Graph shape
-----------
``graph`` is a mapping of package name to an iterable of the package names it
directly depends on (never a bare string).  Every name mentioned anywhere is a
package: a name that appears only as a dependency and never as a key is a leaf
with no dependencies of its own.  Duplicate dependencies collapse to one edge
and a package that lists itself as a dependency is recorded as a one-package
cycle without lengthening any chain.  Names are used verbatim, so they must
be non-blank strings.

Root packages
-------------
A package is a *root* when no other package depends on it -- the entry point
at the top of a dependency tree.  A package that only depends on itself
remains a root.  When every package takes part in a cycle there are no roots
and the report is empty apart from ``nodes`` and ``cycles``.  Callers that
know better may pass ``roots`` explicitly; each name given must be a package
of the graph.

Depth and chains
----------------
A *chain* starts at a package and repeatedly follows one dependency edge.  It
never visits the same package twice, so a cycle can never make a chain (or a
depth) unbounded.  A chain's *depth* is its number of edges: a package with
no dependencies has depth ``0`` and the chain ``(package,)``.  The maximum
depth of a root is the depth of its longest chain, and its deepest chain is
the lexicographically smallest of the longest chains, so the answer is fully
determined by the graph, never by mapping or iteration order.

Once a chain leaves a strongly connected component it can never return to
it, so the only visits that constrain the rest of a chain are the members of
the current component already on it.  The longest simple chain is therefore
memoized per package together with that visited set: an acyclic graph is a
plain longest-path pass, and chains that pass through many small cycles stay
linear in the graph size.  Only a single large cycle component can make the
number of memoized states grow exponentially with its size.

Report
------
:class:`DependencyDepthReport` exposes:

- ``nodes``: every package in the graph, sorted;
- ``roots``: the root packages, sorted;
- ``depths``: root -> maximum dependency depth;
- ``chains``: root -> deepest chain, a tuple from the root to a leaf;
- ``max_depth``: the largest value in ``depths`` (``0`` when there is no root);
- ``deepest_chain``: the deepest chain of the first root (by name) that
  reaches ``max_depth``, or ``()`` when there is no root;
- ``cycles``: dependency cycles as sorted strongly connected components
  (a package depending on itself is reported as a one-name cycle).

``cycles`` names every cycle, including cycles that no root can reach.
``depths`` and ``chains`` are keyed in root-name order and every list in the
report is sorted.  :meth:`DependencyDepthReport.to_dict` renders the report
as a JSON-ready dictionary.

Errors
------
``TypeError`` when ``graph`` is not a mapping, a package or dependency name
is not a string, a dependency list is a bare string or not iterable, or
``roots`` is a bare string or not iterable.  ``ValueError`` for a blank
package or dependency name or for an explicit root that is not a package of
the graph.  Error messages name the kind of value at fault, never the value
itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DependencyDepthReport",
    "analyzeDependencyTreeDepth",
    "analyze_dependency_tree_depth",
]


@dataclass(frozen=True)
class DependencyDepthReport:
    """Maximum dependency depth and deepest chain for each root package.

    ``depths`` maps every root to its maximum dependency depth and ``chains``
    maps every root to its deepest chain, both in root-name order.  Empty
    mappings, ``max_depth == 0`` and ``deepest_chain == ()`` describe a graph
    without roots.  ``cycles`` lists every dependency cycle as a sorted tuple
    of package names.  The two mapping fields are excluded from the hash so
    equal reports hash alike.
    """

    nodes: tuple[str, ...]
    roots: tuple[str, ...]
    depths: dict[str, int] = field(hash=False)
    chains: dict[str, tuple[str, ...]] = field(hash=False)
    max_depth: int
    deepest_chain: tuple[str, ...]
    cycles: tuple[tuple[str, ...], ...]

    @property
    def is_acyclic(self) -> bool:
        """``True`` when the graph contains no dependency cycle."""
        return not self.cycles

    @property
    def depth_by_root(self) -> dict[str, int]:
        """Alias for :attr:`depths`."""
        return self.depths

    @property
    def deepest_chains(self) -> dict[str, tuple[str, ...]]:
        """Alias for :attr:`chains`."""
        return self.chains

    @property
    def deepest_root(self) -> str | None:
        """The first package of :attr:`deepest_chain`, or ``None`` without a root."""
        return self.deepest_chain[0] if self.deepest_chain else None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready, deterministically ordered view of the report."""
        return {
            "nodes": list(self.nodes),
            "roots": list(self.roots),
            "depths": {root: self.depths[root] for root in self.roots},
            "chains": {root: list(self.chains[root]) for root in self.roots},
            "max_depth": self.max_depth,
            "deepest_chain": list(self.deepest_chain),
            "cycles": [list(cycle) for cycle in self.cycles],
            "is_acyclic": self.is_acyclic,
        }


def analyzeDependencyTreeDepth(
    graph: Mapping[str, Iterable[str]],
    *,
    roots: Iterable[str] | None = None,
) -> DependencyDepthReport:
    """Return the maximum dependency depth of every root package in ``graph``.

    ``graph`` maps each package name to the package names it directly depends
    on.  By default the roots are the packages nothing else depends on;
    ``roots`` replaces that set with the names given, each of which must be
    a package of the graph.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for
    blank names or a root that is not in the graph.
    """
    dependencies, self_loops = _normalize_graph(graph)
    nodes = tuple(dependencies)
    root_names = _select_roots(dependencies, roots)
    components, cycles = _strong_components(dependencies, self_loops)
    longest = _ChainFinder(dependencies, components)

    chains = {root: longest.from_root(root) for root in root_names}
    depths = {root: len(chains[root]) - 1 for root in root_names}
    max_depth = max(depths.values(), default=0)
    deepest_chain: tuple[str, ...] = ()
    if root_names:
        deepest_root = min(root for root in root_names if depths[root] == max_depth)
        deepest_chain = chains[deepest_root]
    return DependencyDepthReport(
        nodes=nodes,
        roots=root_names,
        depths=depths,
        chains=chains,
        max_depth=max_depth,
        deepest_chain=deepest_chain,
        cycles=cycles,
    )


#: Snake-case spelling of :func:`analyzeDependencyTreeDepth`.
analyze_dependency_tree_depth = analyzeDependencyTreeDepth


def _normalize_graph(graph: object) -> tuple[dict[str, tuple[str, ...]], set[str]]:
    """Validate ``graph`` and return sorted dependency tuples plus self-loop names.

    The dependency tuples exclude a package's own name; self-dependencies are
    collected separately so they become one-package cycles instead of edges.
    """
    if isinstance(graph, (str, bytes, bytearray)) or not isinstance(graph, Mapping):
        raise TypeError("graph must be a mapping of package names to dependency iterables")
    edges: dict[str, set[str]] = {}
    self_loops: set[str] = set()
    for package, dependencies in graph.items():
        _check_name(package, "package name")
        targets = edges.setdefault(package, set())
        for target in _dependency_names(dependencies):
            _check_name(target, "dependency name")
            edges.setdefault(target, set())
            if target == package:
                self_loops.add(package)
            else:
                targets.add(target)
    return {name: tuple(sorted(edges[name])) for name in sorted(edges)}, self_loops


def _dependency_names(dependencies: object) -> list[object]:
    """Return the entries of one dependency iterable, rejecting bare strings."""
    if isinstance(dependencies, (str, bytes, bytearray)):
        raise TypeError("dependencies must be an iterable of package names, not a string")
    if not isinstance(dependencies, Iterable):
        raise TypeError("dependencies must be an iterable of package names")
    return list(dependencies)


def _check_name(name: object, what: str) -> None:
    """Raise unless ``name`` is a non-blank string."""
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{what} must not be blank")


def _select_roots(
    dependencies: Mapping[str, tuple[str, ...]], roots: Iterable[str] | None
) -> tuple[str, ...]:
    """Return the sorted root names, inferred from the graph or taken from ``roots``."""
    if roots is None:
        depended_on = {target for targets in dependencies.values() for target in targets}
        return tuple(name for name in dependencies if name not in depended_on)
    if isinstance(roots, (str, bytes, bytearray)):
        raise TypeError("roots must be an iterable of package names, not a string")
    if not isinstance(roots, Iterable):
        raise TypeError("roots must be an iterable of package names")
    selected: set[str] = set()
    for name in roots:
        _check_name(name, "root name")
        if name not in dependencies:
            raise ValueError("root is not a package of the graph")
        selected.add(name)
    return tuple(sorted(selected))


def _strong_components(
    dependencies: Mapping[str, tuple[str, ...]], self_loops: set[str]
) -> tuple[dict[str, int], tuple[tuple[str, ...], ...]]:
    """Return each package's component index and the dependency cycles.

    Iterative Tarjan traversal so deep graphs cannot exhaust the recursion
    limit.  Every package shares a component index with the members of its
    strongly connected component; a package on its own has a component of
    one.  ``cycles`` lists the components with more than one member plus any
    package that depends on itself, each sorted, and is sorted overall.
    """
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    component_of: dict[str, int] = {}
    cycles: list[tuple[str, ...]] = []
    next_component = 0

    for start in dependencies:
        if start in index:
            continue
        index[start] = lowlink[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        work: list[tuple[str, list[str]]] = [
            (start, list(reversed(dependencies[start])))
        ]
        while work:
            node, pending = work[-1]
            if pending:
                child = pending.pop()
                if child not in index:
                    index[child] = lowlink[child] = len(index)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, list(reversed(dependencies[child]))))
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                for member in component:
                    component_of[member] = next_component
                next_component += 1
                if len(component) > 1:
                    cycles.append(tuple(sorted(component)))

    grouped = {name for cycle in cycles for name in cycle}
    cycles.extend((name,) for name in self_loops - grouped)
    return component_of, tuple(sorted(cycles))


#: A chain search state: the package and the visited members of its component.
_State = tuple[str, tuple[str, ...]]
#: One stacked frame: the state, its pending child states and the best child chain.
_Frame = tuple[_State, list[_State], tuple[str, ...] | None]


class _ChainFinder:
    """Longest simple dependency chains, memoized per package and cycle visits.

    Once a chain steps out of a strongly connected component it can never
    return to it, so the only visits that constrain the rest of a chain are
    the packages of the current component already on it.  The memo key is
    therefore ``(package, visited members of its component)``; for a package
    outside every cycle that is just the package itself.  The search is
    iterative, so deep chains cannot exhaust the recursion limit, and both
    the length and the lexicographic order of the stored chains make the
    result independent of traversal order.
    """

    def __init__(
        self,
        dependencies: Mapping[str, tuple[str, ...]],
        component_of: Mapping[str, int],
    ) -> None:
        self._dependencies = dependencies
        self._component_of = component_of
        self._memo: dict[_State, tuple[str, ...]] = {}

    def from_root(self, root: str) -> tuple[str, ...]:
        """Return the deepest chain starting at ``root``, smallest on a length tie."""
        return self._chain((root, (root,)))

    def _successor_states(self, state: _State) -> list[_State]:
        """Return the states reachable in one dependency step from ``state``."""
        node, visited = state
        component = self._component_of[node]
        states: list[_State] = []
        for child in self._dependencies[node]:
            if self._component_of[child] != component:
                states.append((child, (child,)))
            elif child not in visited:
                states.append((child, tuple(sorted(visited + (child,)))))
        return states

    def _chain(self, start: _State) -> tuple[str, ...]:
        """Return the deepest chain from state ``start``, memoizing every state met."""
        memo = self._memo
        if start in memo:
            return memo[start]
        stack: list[_Frame] = [(start, self._successor_states(start), None)]
        while stack:
            state, pending, best = stack[-1]
            if pending:
                child = pending.pop()
                if child in memo:
                    stack[-1] = (state, pending, _prefer(best, memo[child]))
                else:
                    stack.append((child, self._successor_states(child), None))
                continue
            stack.pop()
            chain = (state[0],) + best if best is not None else (state[0],)
            memo[state] = chain
            if stack:
                parent_state, parent_pending, parent_best = stack[-1]
                stack[-1] = (parent_state, parent_pending, _prefer(parent_best, chain))
        return memo[start]


def _prefer(
    current: tuple[str, ...] | None, candidate: tuple[str, ...]
) -> tuple[str, ...]:
    """Return the longer of two chains, or the lexicographically smaller on a tie."""
    if current is None or len(candidate) > len(current):
        return candidate
    if len(candidate) == len(current) and candidate < current:
        return candidate
    return current
