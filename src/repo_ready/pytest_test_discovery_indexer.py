"""Statically count pytest tests and parametrize cases per source module.

``build_discovery_index(source_modules, test_files)`` maps every source module
to the unit test suites that exercise it and reports how many test functions
and parametrized cases each suite holds.  ``index_suite(path, source)`` indexes
a single test file.  Both are pure, standard-library functions: test sources
are parsed with :mod:`ast` and never imported or executed, so the result is
the same for a public repo and a private repo checkout and on every run.

Inputs
------
``source_modules`` is an iterable of module paths such as
``"src/pkg/parser.py"``.  ``test_files`` maps a test file path to its source
text.  Paths are stripped of surrounding whitespace, ``\\`` becomes ``/`` and
every path must end in ``.py``.

Discovery (pytest defaults)
---------------------------
* A test file is named ``test_*.py`` or ``*_test.py``; other entries of
  ``test_files`` (``conftest.py``, helpers) are ignored.
* Module-level ``def``/``async def`` functions whose name starts with
  ``test`` are tests.
* Classes whose name starts with ``Test`` and that define no ``__init__`` are
  collected, as are ``unittest.TestCase`` subclasses of any name; their
  ``test*`` methods are tests and nested classes are searched recursively.
* A later definition with the same name shadows an earlier one, exactly as at
  import time, so only the last one is counted.

Case counting
-------------
Every ``@pytest.mark.parametrize`` (or ``@mark.parametrize``) decorator on a
test or on an enclosing class multiplies the case count by the number of
argument values.  The count is static when ``argvalues`` is a list, tuple or
set literal without ``*`` unpacking; an empty literal yields zero cases.  Any
other expression (a name, a call, a comprehension) cannot be counted without
running code, so it contributes a factor of one and marks the test
``dynamic``; the reported cases are then a lower bound.  ``pytestmark``
assignments are not evaluated.

Mapping
-------
A module's key is its file stem, or its package directory for
``__init__.py``.  A suite's key is the file stem without the ``test_`` prefix
or ``_test`` suffix.  A suite matches the modules whose key equals the suite
key or is its longest ``_``-separated prefix, so ``test_parser_edge.py`` maps
to ``parser.py`` unless a ``parser_edge.py`` module exists.  Suites matching no
module are reported as unmatched.

Output
------
A :class:`DiscoveryIndex` whose modules, suites and tests are ordered
deterministically: modules and suites by path, tests by source line.

Errors
------
``TypeError`` when ``source_modules`` is a bare string or not iterable, when
``test_files`` is not a mapping, or when a path or source is not a string.
``ValueError`` for a blank path, a path not ending in ``.py``, a top-level
``__init__.py``, two test paths that normalize to the same file, or a test
file that is not valid Python.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "DiscoveredTest",
    "DiscoveryIndex",
    "ModuleIndex",
    "SuiteIndex",
    "build_discovery_index",
    "index_suite",
]

_SUITE_NAME = re.compile(r"^(?:test_(?P<prefixed>.+)|(?P<suffixed>.+)_test)$")
_PARAMETRIZE_NAMES = frozenset({"pytest.mark.parametrize", "mark.parametrize"})
_LITERAL_SEQUENCES = (ast.List, ast.Tuple, ast.Set)

_FunctionNode = Union[ast.FunctionDef, ast.AsyncFunctionDef]


@dataclass(frozen=True)
class DiscoveredTest:
    """One collected test function and the cases pytest generates for it."""

    node_id: str
    line: int
    cases: int
    dynamic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "line": self.line,
            "cases": self.cases,
            "dynamic": self.dynamic,
        }


@dataclass(frozen=True)
class SuiteIndex:
    """The tests found in one test file."""

    path: str
    tests: tuple[DiscoveredTest, ...]

    @property
    def function_count(self) -> int:
        return len(self.tests)

    @property
    def case_count(self) -> int:
        return sum(test.cases for test in self.tests)

    @property
    def has_dynamic_cases(self) -> bool:
        return any(test.dynamic for test in self.tests)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "function_count": self.function_count,
            "case_count": self.case_count,
            "has_dynamic_cases": self.has_dynamic_cases,
            "tests": [test.to_dict() for test in self.tests],
        }


@dataclass(frozen=True)
class ModuleIndex:
    """A source module and the test suites mapped to it."""

    module: str
    suites: tuple[SuiteIndex, ...]

    @property
    def is_covered(self) -> bool:
        return self.function_count > 0

    @property
    def function_count(self) -> int:
        return sum(suite.function_count for suite in self.suites)

    @property
    def case_count(self) -> int:
        return sum(suite.case_count for suite in self.suites)

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "is_covered": self.is_covered,
            "function_count": self.function_count,
            "case_count": self.case_count,
            "suites": [suite.path for suite in self.suites],
        }


@dataclass(frozen=True)
class DiscoveryIndex:
    """Per-module test counts plus suites that match no source module."""

    modules: tuple[ModuleIndex, ...]
    unmatched_suites: tuple[SuiteIndex, ...]

    @property
    def uncovered_modules(self) -> tuple[str, ...]:
        return tuple(entry.module for entry in self.modules if not entry.is_covered)

    def to_dict(self) -> dict[str, Any]:
        return {
            "modules": [entry.to_dict() for entry in self.modules],
            "unmatched_suites": [suite.to_dict() for suite in self.unmatched_suites],
            "uncovered_modules": list(self.uncovered_modules),
        }


def index_suite(path: str, source: str) -> SuiteIndex:
    """Parse one test file and return its collected tests."""
    normalized = _normalize_path(path)
    if not isinstance(source, str):
        raise TypeError(f"source for {normalized!r} must be a string")
    try:
        tree = ast.parse(source, filename=normalized)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"{normalized!r} is not valid Python: {exc}") from exc
    tests = _collect_body(tree.body, normalized, factor=1, dynamic=False)
    ordered = sorted(tests, key=lambda test: (test.line, test.node_id))
    return SuiteIndex(path=normalized, tests=tuple(ordered))


def build_discovery_index(
    source_modules: Iterable[str], test_files: Mapping[str, str]
) -> DiscoveryIndex:
    """Map each source module to its matching test suites with test counts."""
    if isinstance(source_modules, str) or not isinstance(source_modules, Iterable):
        raise TypeError("source_modules must be an iterable of paths, not a string")
    if not isinstance(test_files, Mapping):
        raise TypeError("test_files must be a mapping of path to source text")

    modules = sorted({_normalize_path(module) for module in source_modules})
    module_keys = {module: _module_key(module) for module in modules}

    suites: dict[str, SuiteIndex] = {}
    for path, source in test_files.items():
        normalized = _normalize_path(path)
        if normalized in suites:
            raise ValueError(f"duplicate test file path {normalized!r}")
        if _suite_key(normalized) is not None:
            suites[normalized] = index_suite(normalized, source)

    known_keys = set(module_keys.values())
    by_key: dict[str, list[SuiteIndex]] = {}
    unmatched: list[SuiteIndex] = []
    for path in sorted(suites):
        target = _match_key(_suite_key(path) or "", known_keys)
        if target is None:
            unmatched.append(suites[path])
        else:
            by_key.setdefault(target, []).append(suites[path])

    return DiscoveryIndex(
        modules=tuple(
            ModuleIndex(module=module, suites=tuple(by_key.get(module_keys[module], ())))
            for module in modules
        ),
        unmatched_suites=tuple(unmatched),
    )


def _normalize_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    normalized = path.strip().replace("\\", "/")
    if not normalized:
        raise ValueError("path must not be blank")
    if not normalized.endswith(".py") or not _stem(normalized):
        raise ValueError(f"path {path!r} is not a Python file")
    return normalized


def _stem(path: str) -> str:
    return path.rsplit("/", 1)[-1][: -len(".py")]


def _module_key(path: str) -> str:
    stem = _stem(path)
    if stem != "__init__":
        return stem
    parts = path.split("/")
    if len(parts) < 2 or not parts[-2]:
        raise ValueError(f"{path!r} has no package directory to name it")
    return parts[-2]


def _suite_key(path: str) -> str | None:
    match = _SUITE_NAME.match(_stem(path))
    if match is None:
        return None
    return match.group("prefixed") or match.group("suffixed")


def _match_key(suite_key: str, known_keys: set[str]) -> str | None:
    parts = suite_key.split("_")
    for end in range(len(parts), 0, -1):
        candidate = "_".join(parts[:end])
        if candidate in known_keys:
            return candidate
    return None


def _collect_body(
    body: list[ast.stmt], prefix: str, *, factor: int, dynamic: bool
) -> list[DiscoveredTest]:
    # Later definitions rebind the name, so only the last one survives.
    latest: dict[str, ast.stmt] = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            latest[node.name] = node

    tests: list[DiscoveredTest] = []
    for node in latest.values():
        if isinstance(node, ast.ClassDef):
            if _is_test_class(node):
                cls_factor, cls_dynamic = _parametrize_factor(node.decorator_list)
                tests.extend(
                    _collect_body(
                        node.body,
                        f"{prefix}::{node.name}",
                        factor=factor * cls_factor,
                        dynamic=dynamic or cls_dynamic,
                    )
                )
        elif node.name.startswith("test"):
            tests.append(_discovered(node, prefix, factor, dynamic))
    return tests


def _discovered(node: _FunctionNode, prefix: str, factor: int, dynamic: bool) -> DiscoveredTest:
    own_factor, own_dynamic = _parametrize_factor(node.decorator_list)
    return DiscoveredTest(
        node_id=f"{prefix}::{node.name}",
        line=node.lineno,
        cases=factor * own_factor,
        dynamic=dynamic or own_dynamic,
    )


def _is_test_class(node: ast.ClassDef) -> bool:
    if any(_dotted_name(base).rsplit(".", 1)[-1] == "TestCase" for base in node.bases):
        return True
    if not node.name.startswith("Test"):
        return False
    return not any(
        isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__init__"
        for item in node.body
    )


def _parametrize_factor(decorators: list[ast.expr]) -> tuple[int, bool]:
    counts: list[int] = []
    dynamic = False
    for decorator in decorators:
        if not isinstance(decorator, ast.Call):
            continue
        if _dotted_name(decorator.func) not in _PARAMETRIZE_NAMES:
            continue
        count = _argvalues_count(decorator)
        if count is None:
            dynamic = True
        else:
            counts.append(count)
    return math.prod(counts), dynamic


def _argvalues_count(call: ast.Call) -> int | None:
    argvalues: ast.expr | None = call.args[1] if len(call.args) >= 2 else None
    for keyword in call.keywords:
        if keyword.arg == "argvalues":
            argvalues = keyword.value
    if not isinstance(argvalues, _LITERAL_SEQUENCES):
        return None
    if any(isinstance(element, ast.Starred) for element in argvalues.elts):
        return None
    return len(argvalues.elts)


def _dotted_name(node: ast.expr) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    parts.append(node.id)
    return ".".join(reversed(parts))
