"""Score pytest assertion density and flag empty or assertion-free tests.

``score_source(source, path)`` parses one test module with :mod:`ast` -- it
never imports or executes it -- and reports every test function it finds.
``score_sources(sources)`` does the same for a mapping of path to source, as
collected from a public repo or a private repo alike.  Results depend only
on the arguments: the same input always yields the same report.

Test discovery follows pytest's defaults: a module-level ``def test_*`` or
``async def test_*``, and a ``test_*`` method of a module-level class whose
name starts with ``Test``.  Nested helper functions are not tests.

An assertion is any of:

- an ``assert`` statement;
- a call whose attribute or name starts with ``assert`` (``self.assertEqual``,
  ``mock.assert_called_once_with``, a local ``assert_valid`` helper);
- a call of ``pytest.raises``, ``pytest.warns``, ``pytest.deprecated_call``
  or ``pytest.fail`` (or the bare names, when imported directly).

Code inside nested functions, classes and lambdas is not counted, because it
does not run unless something calls it.

Each test with no assertion yields one :class:`AssertionFinding`:
:data:`EMPTY_BODY` when the body holds nothing but a docstring, ``pass`` or
``...``, and :data:`NO_ASSERTIONS` otherwise.  The Graded score is the
percentage of tests that are not flagged, rounded to one decimal; a module
with no tests scores 100.0 because there is nothing to flag.

Invalid input raises: a non-``str`` source or path raises ``TypeError``, a
blank path or a source that is not valid Python raises ``ValueError``.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass

EMPTY_BODY = "empty_body"
NO_ASSERTIONS = "no_assertions"

ASSERTION_CALLS = frozenset({"raises", "warns", "deprecated_call", "fail"})

SIGNATURE = "The Ormas team"

_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


@dataclass(frozen=True)
class FunctionStats:
    """Assertion statistics for one discovered test function."""

    path: str
    name: str
    line: int
    assertions: int
    statements: int

    @property
    def density(self) -> float:
        """Assertions per executable statement, rounded to three decimals."""
        if self.statements == 0:
            return 0.0
        return round(self.assertions / self.statements, 3)


@dataclass(frozen=True)
class AssertionFinding:
    """One flagged test function."""

    path: str
    name: str
    line: int
    kind: str

    @property
    def message(self) -> str:
        if self.kind == EMPTY_BODY:
            return f"{self.name} has an empty body (only pass, ... or a docstring)"
        return f"{self.name} contains no assertions"


@dataclass(frozen=True)
class DensityReport:
    """Aggregate result for one or more test modules."""

    tests: tuple[FunctionStats, ...]
    findings: tuple[AssertionFinding, ...]

    @property
    def total_assertions(self) -> int:
        return sum(test.assertions for test in self.tests)

    @property
    def mean_assertions(self) -> float:
        """Average assertions per test, rounded to three decimals."""
        if not self.tests:
            return 0.0
        return round(self.total_assertions / len(self.tests), 3)

    @property
    def score(self) -> float:
        """Graded score: percentage of tests that are not flagged."""
        if not self.tests:
            return 100.0
        passing = len(self.tests) - len(self.findings)
        return round(100.0 * passing / len(self.tests), 1)


def _is_assertion_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Attribute):
        name = func.attr
        if (
            name in ASSERTION_CALLS
            and isinstance(func.value, ast.Name)
            and func.value.id == "pytest"
        ):
            return True
    elif isinstance(func, ast.Name):
        name = func.id
        if name in ASSERTION_CALLS:
            return True
    else:
        return False
    return name.startswith("assert")


def _walk_own_scope(statements: list[ast.stmt]) -> list[ast.AST]:
    """Return every node under ``statements`` without entering nested scopes."""
    nodes: list[ast.AST] = []
    pending: list[ast.AST] = list(reversed(statements))
    while pending:
        node = pending.pop()
        nodes.append(node)
        if isinstance(node, _NESTED_SCOPES):
            continue
        pending.extend(reversed(list(ast.iter_child_nodes(node))))
    return nodes


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    first = body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return body[1:]
    return body


def _is_placeholder(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.Pass):
        return True
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and statement.value.value is Ellipsis
    )


def _iter_test_functions(
    tree: ast.Module,
) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    found: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test"):
                found.append((node.name, node))
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for member in node.body:
                if isinstance(
                    member, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and member.name.startswith("test"):
                    found.append((f"{node.name}.{member.name}", member))
    return found


def _analyse(
    path: str, name: str, func: ast.FunctionDef | ast.AsyncFunctionDef
) -> tuple[FunctionStats, AssertionFinding | None]:
    body = _strip_docstring(func.body)
    nodes = _walk_own_scope(body)
    assertions = sum(
        1
        for node in nodes
        if isinstance(node, ast.Assert)
        or (isinstance(node, ast.Call) and _is_assertion_call(node))
    )
    statements = sum(
        1
        for node in nodes
        if isinstance(node, ast.stmt) and not _is_placeholder(node)
    )
    stats = FunctionStats(path, name, func.lineno, assertions, statements)
    if assertions:
        return stats, None
    kind = EMPTY_BODY if all(_is_placeholder(stmt) for stmt in body) else NO_ASSERTIONS
    return stats, AssertionFinding(path, name, func.lineno, kind)


def _validate_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path.strip():
        raise ValueError("path must be a non-blank string")
    return path


def _scan(
    source: object, path: object
) -> tuple[list[FunctionStats], list[AssertionFinding]]:
    valid_path = _validate_path(path)
    if not isinstance(source, str):
        raise TypeError(f"source must be a str, got {type(source).__name__}")
    try:
        tree = ast.parse(source, filename=valid_path)
    except SyntaxError as exc:
        raise ValueError(f"{valid_path}: not valid Python: {exc.msg}") from exc
    tests: list[FunctionStats] = []
    findings: list[AssertionFinding] = []
    for name, func in _iter_test_functions(tree):
        stats, finding = _analyse(valid_path, name, func)
        tests.append(stats)
        if finding is not None:
            findings.append(finding)
    return tests, findings


def score_source(source: str, path: str = "<string>") -> DensityReport:
    """Score the test functions defined in one module's ``source``."""
    tests, findings = _scan(source, path)
    return DensityReport(tuple(tests), tuple(findings))


def score_sources(sources: Mapping[str, str]) -> DensityReport:
    """Score several modules given as ``{path: source}``, ordered by path."""
    if not isinstance(sources, Mapping):
        raise TypeError(f"sources must be a mapping, got {type(sources).__name__}")
    for path in sources:
        _validate_path(path)
    tests: list[FunctionStats] = []
    findings: list[AssertionFinding] = []
    for path in sorted(sources):
        module_tests, module_findings = _scan(sources[path], path)
        tests.extend(module_tests)
        findings.extend(module_findings)
    return DensityReport(tuple(tests), tuple(findings))


def render_markdown(report: DensityReport) -> str:
    """Render ``report`` as a Markdown summary signed by the Ormas team."""
    lines = [
        "# Graded test assertion density",
        "",
        f"- Tests: {len(report.tests)}",
        f"- Assertions: {report.total_assertions}",
        f"- Mean assertions per test: {report.mean_assertions:.3f}",
        f"- Flagged tests: {len(report.findings)}",
        f"- Graded score: {report.score:.1f}/100",
        "",
    ]
    if report.findings:
        lines.append("## Flagged tests")
        lines.append("")
        for finding in report.findings:
            lines.append(
                f"- `{finding.path}:{finding.line}` {finding.kind}: {finding.message}"
            )
    else:
        lines.append("No empty or assertion-free tests found.")
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)


def test_score_source_flags_empty_and_assertion_free_tests():
    report = score_source(
        "def test_a():\n    assert 1\n"
        "def test_b():\n    pass\n"
        "def test_c():\n    x = 1\n"
    )
    assert [(f.name, f.kind) for f in report.findings] == [
        ("test_b", EMPTY_BODY),
        ("test_c", NO_ASSERTIONS),
    ]
    assert report.score == 33.3


def test_score_source_with_no_tests_scores_full():
    assert score_source("x = 1\n").score == 100.0
