"""Evaluate declarative architectural invariants over a module graph.

Pure standard library.  :func:`evaluate_invariants` checks a module graph
(for example the imports of a public repo or a private repo) against a list
of declarative rules and returns a deterministic :class:`InvariantReport`.

The graph is a mapping from module name to an iterable of the module names it
imports.  Modules that only appear as import targets are part of the graph
with no imports of their own.  Module names are dotted strings; surrounding
whitespace is stripped.  An empty name raises :class:`ValueError` and a
non-string name raises :class:`TypeError`.

Rules are :class:`InvariantRule` objects or mappings with the same fields.
``id`` and ``kind`` are required; ``severity`` defaults to ``error``.

``forbidden_import``
    ``source`` and ``target`` are glob patterns (``*`` and ``?``, matched
    against the whole dotted name).  Every edge whose importer matches
    ``source`` and whose imported module matches ``target`` is a violation.
    ``allow`` is an optional list of exceptions given as
    ``[source_pattern, target_pattern]`` pairs.
``no_cycles``
    Every strongly connected component with more than one module, or a
    module importing itself, is one violation.  ``scope`` is an optional glob
    pattern restricting the check to matching modules.
``layers``
    ``layers`` is an ordered list of glob patterns from the highest layer to
    the lowest.  A module may import modules in its own layer or a lower
    one; an edge pointing to a higher layer is a violation.  Modules that
    match no layer are ignored; a module belongs to the first layer that fits.

Violations are sorted and the evaluation never depends on input order.
A report is Graded ``passed`` only when it has no ``error`` violations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Any, Iterable, Mapping, Sequence

KINDS = ("forbidden_import", "no_cycles", "layers")
SEVERITIES = ("error", "warning")


@dataclass(frozen=True)
class InvariantRule:
    """One declarative invariant."""

    id: str
    kind: str
    severity: str = "error"
    source: str = "*"
    target: str = "*"
    allow: tuple[tuple[str, str], ...] = ()
    scope: str = "*"
    layers: tuple[str, ...] = ()


@dataclass(frozen=True, order=True)
class Violation:
    """One broken invariant: the rule, the modules involved and a message."""

    rule_id: str
    modules: tuple[str, ...]
    severity: str
    message: str


@dataclass(frozen=True)
class InvariantReport:
    """Sorted violations and the Graded pass flag."""

    violations: tuple[Violation, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return not any(v.severity == "error" for v in self.violations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": [
                {
                    "rule_id": v.rule_id,
                    "modules": list(v.modules),
                    "severity": v.severity,
                    "message": v.message,
                }
                for v in self.violations
            ],
        }


def _name(value: Any, what: str = "module name") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError(f"{what} must not be empty")
    return text


def _pattern_list(value: Any, what: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise TypeError(f"{what}s must be a list of patterns")
    return tuple(_name(item, what) for item in value)


def normalize_graph(graph: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Return a sorted, de-duplicated adjacency mapping covering all modules."""
    if not isinstance(graph, Mapping):
        raise TypeError("graph must be a mapping of module to imports")
    result: dict[str, set[str]] = {}
    for module, imports in graph.items():
        src = _name(module)
        if isinstance(imports, str) or not isinstance(imports, Iterable):
            raise TypeError(f"imports of {src!r} must be an iterable of names")
        deps = result.setdefault(src, set())
        for imported in imports:
            dst = _name(imported)
            deps.add(dst)
            result.setdefault(dst, set())
    return {m: tuple(sorted(result[m])) for m in sorted(result)}


def parse_rule(rule: InvariantRule | Mapping[str, Any]) -> InvariantRule:
    """Validate a rule or rule mapping and return an :class:`InvariantRule`."""
    if isinstance(rule, InvariantRule):
        data: Mapping[str, Any] = {
            name: getattr(rule, name) for name in InvariantRule.__dataclass_fields__
        }
    elif isinstance(rule, Mapping):
        data = rule
    else:
        raise TypeError("rule must be an InvariantRule or a mapping")
    unknown = sorted(str(k) for k in set(data) - set(InvariantRule.__dataclass_fields__))
    if unknown:
        raise ValueError(f"unknown rule fields: {', '.join(unknown)}")
    if "id" not in data or "kind" not in data:
        raise ValueError("rule requires 'id' and 'kind'")
    rule_id = _name(data["id"], "rule id")
    kind = _name(data["kind"], "rule kind")
    if kind not in KINDS:
        raise ValueError(f"unknown rule kind: {kind!r}")
    severity = _name(data.get("severity", "error"), "severity")
    if severity not in SEVERITIES:
        raise ValueError(f"unknown severity: {severity!r}")
    allow: list[tuple[str, str]] = []
    for pair in data.get("allow", ()):
        if isinstance(pair, str) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError("allow entries must be [source, target] pairs")
        allow.append((_name(pair[0], "allow source"), _name(pair[1], "allow target")))
    layers = _pattern_list(data.get("layers", ()), "layer")
    if kind == "layers" and not layers:
        raise ValueError("a layers rule requires at least one layer")
    return InvariantRule(
        id=rule_id,
        kind=kind,
        severity=severity,
        source=_name(data.get("source", "*"), "source"),
        target=_name(data.get("target", "*"), "target"),
        allow=tuple(allow),
        scope=_name(data.get("scope", "*"), "scope"),
        layers=layers,
    )


def _forbidden(rule: InvariantRule, graph: Mapping[str, tuple[str, ...]]) -> list[Violation]:
    out = []
    for src, deps in graph.items():
        if not fnmatchcase(src, rule.source):
            continue
        for dst in deps:
            if not fnmatchcase(dst, rule.target):
                continue
            if any(fnmatchcase(src, a) and fnmatchcase(dst, b) for a, b in rule.allow):
                continue
            out.append(
                Violation(rule.id, (src, dst), rule.severity, f"{src} must not import {dst}")
            )
    return out


def _components(graph: Mapping[str, tuple[str, ...]], nodes: set[str]) -> list[list[str]]:
    """Tarjan strongly connected components, iterative and deterministic."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    comps: list[list[str]] = []
    counter = 0

    def successors(node: str) -> Any:
        return iter([d for d in graph[node] if d in nodes])

    for root in sorted(nodes):
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, successors(root))]
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, successors(nxt)))
                    advanced = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                comp = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    comp.append(member)
                    if member == node:
                        break
                comps.append(sorted(comp))
    return comps


def _cycles(rule: InvariantRule, graph: Mapping[str, tuple[str, ...]]) -> list[Violation]:
    nodes = {m for m in graph if fnmatchcase(m, rule.scope)}
    out = []
    for comp in _components(graph, nodes):
        if len(comp) > 1 or comp[0] in graph[comp[0]]:
            out.append(
                Violation(rule.id, tuple(comp), rule.severity, "import cycle: " + " <-> ".join(comp))
            )
    return out


def _layers(rule: InvariantRule, graph: Mapping[str, tuple[str, ...]]) -> list[Violation]:
    def layer_of(module: str) -> int | None:
        for i, pattern in enumerate(rule.layers):
            if fnmatchcase(module, pattern):
                return i
        return None

    out = []
    for src, deps in graph.items():
        src_layer = layer_of(src)
        if src_layer is None:
            continue
        for dst in deps:
            dst_layer = layer_of(dst)
            if dst_layer is not None and dst_layer < src_layer:
                out.append(
                    Violation(
                        rule.id,
                        (src, dst),
                        rule.severity,
                        f"{src} (layer {src_layer}) must not import {dst} (higher layer {dst_layer})",
                    )
                )
    return out


_EVALUATORS = {"forbidden_import": _forbidden, "no_cycles": _cycles, "layers": _layers}


def evaluate_invariants(
    graph: Mapping[str, Iterable[str]],
    rules: Iterable[InvariantRule | Mapping[str, Any]],
) -> InvariantReport:
    """Evaluate ``rules`` over ``graph`` and return a sorted report.

    Duplicate rule ids raise :class:`ValueError`.
    """
    if isinstance(rules, (str, Mapping)) or not isinstance(rules, Iterable):
        raise TypeError("rules must be an iterable of rules")
    normalized = normalize_graph(graph)
    parsed = [parse_rule(r) for r in rules]
    ids = [r.id for r in parsed]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate rule ids")
    found: list[Violation] = []
    for rule in parsed:
        found.extend(_EVALUATORS[rule.kind](rule, normalized))
    return InvariantReport(tuple(sorted(set(found))))
