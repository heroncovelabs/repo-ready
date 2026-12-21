"""Rank Python functions by cyclomatic complexity and length for Graded waves.

``rank_module_complexity(sources)`` parses injected Python module sources --
a mapping of module path to source text, taken from a public repo or a
private repo -- with :mod:`ast`, measures every function and method, and
groups the functions that exceed the configured thresholds into bounded
refactor waves suitable for Graded jobs.  Nothing is read from disk, imported
or executed: the result depends only on the supplied sources and options.

Measurements
------------
Every ``def`` and ``async def`` is measured, including methods and nested
functions.  Its qualified name joins the enclosing class and function names
with dots (``Outer.method``, ``outer.inner``).  Its *length* is the number of
source lines from the ``def`` line to its last line (decorators excluded).

Its *cyclomatic complexity* is ``1`` plus one for each decision point in its
own body:

- ``if`` statements, conditional expressions, ``for`` / ``async for`` and
  ``while`` loops, and ``except`` clauses;
- each comprehension ``for`` clause and each of its ``if`` filters;
- each extra operand of a boolean ``and`` / ``or`` chain;
- each ``match`` case except a bare ``case _:`` without a guard.

The bodies of nested functions and classes are measured separately and never
add to the enclosing function; lambdas count toward the function that holds
them.  Module-level code is not a function and is not ranked.

Candidates and waves
--------------------
A function is a *refactor candidate* when its complexity exceeds
``complexity_threshold`` or its length exceeds ``length_threshold``; its
``reasons`` name which limits it exceeds.  Functions are ranked by
complexity, then length (both descending), then path, line and qualified
name, so the order never depends on mapping or iteration order.  Candidates
are split in rank order into waves of at most ``wave_size`` functions, so
each Graded wave stays bounded and the riskiest functions come first.

Modules that fail to parse are listed in ``unparsable`` instead of aborting
the whole ranking.

Errors
------
``TypeError`` when ``sources`` is not a mapping, a path or source is not a
string, or an option is not an integer (``bool`` included).  ``ValueError``
for a blank path or an option below ``1``.  Error messages name the kind of
value at fault, never the value itself.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "ComplexityRanking",
    "FunctionComplexity",
    "RefactorWave",
    "rank_module_complexity",
    "render_markdown",
]

DEFAULT_COMPLEXITY_THRESHOLD = 10
DEFAULT_LENGTH_THRESHOLD = 50
DEFAULT_WAVE_SIZE = 5

_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_BRANCH_NODES = (
    ast.If,
    ast.IfExp,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
)


@dataclass(frozen=True)
class FunctionComplexity:
    """Complexity and length of one function, with its candidate verdict."""

    path: str
    qualname: str
    lineno: int
    end_lineno: int
    length: int
    complexity: int
    reasons: tuple[str, ...]

    @property
    def is_candidate(self) -> bool:
        """``True`` when the function exceeds at least one threshold."""
        return bool(self.reasons)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the measurement."""
        return {
            "path": self.path,
            "qualname": self.qualname,
            "lineno": self.lineno,
            "end_lineno": self.end_lineno,
            "length": self.length,
            "complexity": self.complexity,
            "reasons": list(self.reasons),
            "is_candidate": self.is_candidate,
        }


@dataclass(frozen=True)
class RefactorWave:
    """One bounded Graded wave of refactor candidates, numbered from ``1``."""

    number: int
    functions: tuple[FunctionComplexity, ...]

    @property
    def paths(self) -> tuple[str, ...]:
        """The distinct module paths the wave touches, sorted."""
        return tuple(sorted({function.path for function in self.functions}))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the wave."""
        return {
            "number": self.number,
            "paths": list(self.paths),
            "functions": [function.to_dict() for function in self.functions],
        }


@dataclass(frozen=True)
class ComplexityRanking:
    """Every measured function in rank order plus the candidate waves."""

    functions: tuple[FunctionComplexity, ...]
    waves: tuple[RefactorWave, ...]
    unparsable: tuple[str, ...]
    complexity_threshold: int
    length_threshold: int
    wave_size: int

    @property
    def candidates(self) -> tuple[FunctionComplexity, ...]:
        """The refactor candidates, in rank order."""
        return tuple(function for function in self.functions if function.is_candidate)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready, deterministically ordered view of the ranking."""
        return {
            "complexity_threshold": self.complexity_threshold,
            "length_threshold": self.length_threshold,
            "wave_size": self.wave_size,
            "functions": [function.to_dict() for function in self.functions],
            "candidate_count": len(self.candidates),
            "waves": [wave.to_dict() for wave in self.waves],
            "unparsable": list(self.unparsable),
        }


def rank_module_complexity(
    sources: Mapping[str, str],
    *,
    complexity_threshold: int = DEFAULT_COMPLEXITY_THRESHOLD,
    length_threshold: int = DEFAULT_LENGTH_THRESHOLD,
    wave_size: int = DEFAULT_WAVE_SIZE,
) -> ComplexityRanking:
    """Measure every function in ``sources`` and group candidates into waves.

    ``sources`` maps module paths to Python source text.  Raises
    ``TypeError`` for wrongly typed inputs and ``ValueError`` for a blank
    path or an option below ``1``.
    """
    modules = _normalize_sources(sources)
    _check_option(complexity_threshold, "complexity_threshold")
    _check_option(length_threshold, "length_threshold")
    _check_option(wave_size, "wave_size")

    functions: list[FunctionComplexity] = []
    unparsable: list[str] = []
    for path, source in modules:
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            unparsable.append(path)
            continue
        for qualname, node in _iter_functions(tree):
            functions.append(
                _measure(path, qualname, node, complexity_threshold, length_threshold)
            )

    functions.sort(
        key=lambda f: (-f.complexity, -f.length, f.path, f.lineno, f.qualname)
    )
    candidates = [function for function in functions if function.is_candidate]
    waves = tuple(
        RefactorWave(
            number=start // wave_size + 1,
            functions=tuple(candidates[start : start + wave_size]),
        )
        for start in range(0, len(candidates), wave_size)
    )
    return ComplexityRanking(
        functions=tuple(functions),
        waves=waves,
        unparsable=tuple(unparsable),
        complexity_threshold=complexity_threshold,
        length_threshold=length_threshold,
        wave_size=wave_size,
    )


def render_markdown(ranking: ComplexityRanking) -> str:
    """Render ``ranking`` as a Markdown refactor plan signed by The Ormas team."""
    lines = [
        "# Refactor candidates for Graded waves",
        "",
        f"Thresholds: complexity > {ranking.complexity_threshold}, "
        f"length > {ranking.length_threshold} lines; "
        f"at most {ranking.wave_size} functions per wave.",
        "",
    ]
    if not ranking.waves:
        lines += ["No function exceeds the thresholds.", ""]
    for wave in ranking.waves:
        lines += [
            f"## Wave {wave.number}",
            "",
            "| Function | Path | Line | Complexity | Length | Reasons |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| `{f.qualname}` | `{f.path}` | {f.lineno} | {f.complexity} "
            f"| {f.length} | {', '.join(f.reasons)} |"
            for f in wave.functions
        ]
        lines.append("")
    if ranking.unparsable:
        lines += ["## Unparsable modules", ""]
        lines += [f"- `{path}`" for path in ranking.unparsable]
        lines.append("")
    lines.append("The Ormas team")
    return "\n".join(lines) + "\n"


def _normalize_sources(sources: object) -> list[tuple[str, str]]:
    """Validate ``sources`` and return ``(path, source)`` pairs sorted by path."""
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of module paths to source text")
    modules: list[tuple[str, str]] = []
    for path, source in sources.items():
        if not isinstance(path, str):
            raise TypeError(f"module path must be a string, got {type(path).__name__}")
        if not path.strip():
            raise ValueError("module path must not be blank")
        if not isinstance(source, str):
            raise TypeError(f"module source must be a string, got {type(source).__name__}")
        modules.append((path, source))
    return sorted(modules)


def _check_option(value: object, name: str) -> None:
    """Raise unless ``value`` is an integer of at least ``1``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")


def _iter_functions(tree: ast.Module) -> list[tuple[str, _FunctionNode]]:
    """Return ``(qualname, node)`` for every function in ``tree``, in source order."""
    found: list[tuple[str, _FunctionNode]] = []
    stack: list[tuple[ast.AST, str]] = [(tree, "")]
    while stack:
        node, prefix = stack.pop()
        children: list[tuple[ast.AST, str]] = []
        for child in ast.iter_child_nodes(node):
            if isinstance(child, _SCOPE_NODES):
                qualname = prefix + child.name
                if not isinstance(child, ast.ClassDef):
                    found.append((qualname, child))
                children.append((child, qualname + "."))
            else:
                children.append((child, prefix))
        stack.extend(reversed(children))
    return sorted(found, key=lambda item: (item[1].lineno, item[1].col_offset))


def _measure(
    path: str,
    qualname: str,
    node: _FunctionNode,
    complexity_threshold: int,
    length_threshold: int,
) -> FunctionComplexity:
    """Return the measurement of one function against the thresholds."""
    end_lineno = node.end_lineno if node.end_lineno is not None else node.lineno
    length = end_lineno - node.lineno + 1
    complexity = _cyclomatic_complexity(node)
    reasons: list[str] = []
    if complexity > complexity_threshold:
        reasons.append("complexity")
    if length > length_threshold:
        reasons.append("length")
    return FunctionComplexity(
        path=path,
        qualname=qualname,
        lineno=node.lineno,
        end_lineno=end_lineno,
        length=length,
        complexity=complexity,
        reasons=tuple(reasons),
    )


def _cyclomatic_complexity(function: _FunctionNode) -> int:
    """Return ``1`` plus the decision points in the function's own body."""
    complexity = 1
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPE_NODES):
            continue
        complexity += _decision_points(node)
        stack.extend(ast.iter_child_nodes(node))
    return complexity


def _decision_points(node: ast.AST) -> int:
    """Return how many decision points ``node`` itself contributes."""
    if isinstance(node, _BRANCH_NODES):
        return 1
    if isinstance(node, ast.BoolOp):
        return len(node.values) - 1
    if isinstance(node, ast.comprehension):
        return 1 + len(node.ifs)
    if isinstance(node, ast.match_case):
        is_wildcard = (
            isinstance(node.pattern, ast.MatchAs)
            and node.pattern.pattern is None
            and node.pattern.name is None
        )
        return 0 if is_wildcard and node.guard is None else 1
    return 0
