"""Static pytest marker and fixture inventory for a public repo or private repo.

The scanner parses Python files with :mod:`ast` (nothing is imported or
executed) and reports, per test, the pytest markers that apply (decorators,
class-level and module-level ``pytestmark``) and the fixtures it requests.
Tests are classified into the categories ``network``, ``slow`` and
``integration`` from marker names and from fixture-name hints.

Output ordering is deterministic (sorted by path, line, name).  Only the
Python standard library is used.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Iterable

__all__ = [
    "CATEGORIES",
    "MARKER_CATEGORIES",
    "classify",
    "scan_repo",
    "scan_source",
]

CATEGORIES = ("integration", "network", "slow")

# Marker name -> category.
MARKER_CATEGORIES: dict[str, str] = {
    "network": "network",
    "internet": "network",
    "online": "network",
    "slow": "slow",
    "integration": "integration",
    "e2e": "integration",
}

# Substrings of fixture names that hint at a category.
_FIXTURE_HINTS: tuple[tuple[str, str], ...] = (
    ("network", "network"),
    ("socket", "network"),
    ("http_server", "network"),
    ("live_server", "network"),
    ("slow", "slow"),
    ("integration", "integration"),
    ("docker", "integration"),
    ("database", "integration"),
)

_SKIP_DIRS = frozenset(
    {".git", ".hg", ".svn", ".tox", ".nox", ".venv", "venv", "node_modules",
     "__pycache__", "build", "dist", ".eggs"}
)
_BUILTIN_MARKS = frozenset(
    {"parametrize", "skip", "skipif", "xfail", "usefixtures", "filterwarnings"}
)


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _marker_name(node: ast.AST) -> str | None:
    """Return ``X`` for ``pytest.mark.X`` / ``pytest.mark.X(...)`` else None."""
    if isinstance(node, ast.Call):
        node = node.func
    name = _dotted(node)
    if name.startswith("pytest.mark.") and name.count(".") == 2:
        return name.split(".")[2]
    if name.startswith("mark.") and name.count(".") == 1:
        return name.split(".")[1]
    return None


def _fixture_decorator(node: ast.AST) -> ast.Call | bool:
    target = node.func if isinstance(node, ast.Call) else node
    if _dotted(target) in ("pytest.fixture", "fixture"):
        return node if isinstance(node, ast.Call) else True
    return False


def _marks_from(nodes: Iterable[ast.AST]) -> list[str]:
    out: list[str] = []
    for node in nodes:
        if isinstance(node, (ast.List, ast.Tuple)):
            out.extend(_marks_from(node.elts))
            continue
        name = _marker_name(node)
        if name:
            out.append(name)
    return out


def _usefixtures(decorators: Iterable[ast.AST]) -> list[str]:
    out: list[str] = []
    for dec in decorators:
        if _marker_name(dec) == "usefixtures" and isinstance(dec, ast.Call):
            for arg in dec.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    out.append(arg.value)
    return out


def _pytestmark(body: list[ast.stmt]) -> list[str]:
    marks: list[str] = []
    for stmt in body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets
        ):
            marks.extend(_marks_from([stmt.value]))
    return marks


def _args(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    a = fn.args
    names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    return [n for n in names if n not in ("self", "cls")]


def _const_kw(call: ast.Call, key: str) -> object:
    for kw in call.keywords:
        if kw.arg == key and isinstance(kw.value, ast.Constant):
            return kw.value.value
    return None


def classify(markers: Iterable[str], fixtures: Iterable[str] = ()) -> list[str]:
    """Return the sorted categories implied by markers and fixture names."""
    found: set[str] = set()
    for marker in markers:
        category = MARKER_CATEGORIES.get(marker)
        if category:
            found.add(category)
    for fixture in fixtures:
        lowered = fixture.lower()
        for hint, category in _FIXTURE_HINTS:
            if hint in lowered:
                found.add(category)
    return sorted(found)


def scan_source(source: str, path: str = "<string>") -> dict[str, object]:
    """Scan one module's source text.

    Returns ``{"path", "tests", "fixtures", "error"}``; ``error`` is a string
    when the source has a syntax error (and the lists are then empty).
    """
    result: dict[str, object] = {"path": path, "tests": [], "fixtures": [], "error": None}
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    tests: list[dict[str, object]] = []
    fixtures: list[dict[str, object]] = []

    def visit_function(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        inherited: list[str],
        class_name: str | None,
    ) -> None:
        for dec in fn.decorator_list:
            fx = _fixture_decorator(dec)
            if not fx:
                continue
            name = fn.name
            scope = "function"
            autouse = False
            if isinstance(fx, ast.Call):
                given = _const_kw(fx, "name")
                if isinstance(given, str):
                    name = given
                given = _const_kw(fx, "scope")
                if isinstance(given, str):
                    scope = given
                autouse = bool(_const_kw(fx, "autouse"))
            fixtures.append({
                "name": name,
                "line": fn.lineno,
                "scope": scope,
                "autouse": autouse,
                "class": class_name,
                "requires": sorted(_args(fn)),
                "categories": classify([], [name]),
            })
            return
        if not fn.name.startswith("test"):
            return
        markers = sorted(set(inherited + _marks_from(fn.decorator_list)))
        requested = sorted(set(_args(fn) + _usefixtures(fn.decorator_list)))
        tests.append({
            "name": fn.name,
            "class": class_name,
            "line": fn.lineno,
            "markers": markers,
            "custom_markers": sorted(m for m in markers if m not in _BUILTIN_MARKS),
            "fixtures": requested,
            "categories": classify(markers, requested),
        })

    def visit_body(body: list[ast.stmt], inherited: list[str], class_name: str | None) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit_function(stmt, inherited, class_name)
            elif isinstance(stmt, ast.ClassDef) and class_name is None:
                if not stmt.name.startswith("Test"):
                    # Collect fixtures only; tests in non-Test classes are not collected.
                    visit_body([s for s in stmt.body
                                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and any(_fixture_decorator(d) for d in s.decorator_list)],
                               [], stmt.name)
                    continue
                cls_marks = inherited + _marks_from(stmt.decorator_list) + _pytestmark(stmt.body)
                visit_body(stmt.body, cls_marks, stmt.name)

    visit_body(tree.body, _pytestmark(tree.body), None)
    tests.sort(key=lambda t: (t["line"], t["name"]))  # type: ignore[arg-type,return-value]
    fixtures.sort(key=lambda f: (f["line"], f["name"]))  # type: ignore[arg-type,return-value]
    result["tests"] = tests
    result["fixtures"] = fixtures
    return result


def _iter_python_files(root: str) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _SKIP_DIRS and not d.endswith(".egg-info")
        )
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                found.append(os.path.join(dirpath, filename))
    return found


def scan_repo(root: str) -> dict[str, object]:
    """Scan every ``test_*.py``, ``*_test.py`` and ``conftest.py`` under ``root``."""
    files: list[dict[str, object]] = []
    for full in _iter_python_files(root):
        base = os.path.basename(full)
        if not (base == "conftest.py" or base.startswith("test_") or base.endswith("_test.py")):
            continue
        rel = os.path.relpath(full, root).replace(os.sep, "/")
        try:
            with open(full, encoding="utf-8") as handle:
                text = handle.read()
        except (OSError, UnicodeDecodeError) as exc:
            files.append({"path": rel, "tests": [], "fixtures": [],
                          "error": f"{type(exc).__name__}: {exc}"})
            continue
        files.append(scan_source(text, rel))
    files.sort(key=lambda f: str(f["path"]))

    marker_counts: dict[str, int] = {}
    category_counts = {c: 0 for c in CATEGORIES}
    category_tests: dict[str, list[str]] = {c: [] for c in CATEGORIES}
    test_total = 0
    fixture_total = 0
    for entry in files:
        fixture_total += len(entry["fixtures"])  # type: ignore[arg-type]
        for test in entry["tests"]:  # type: ignore[attr-defined]
            test_total += 1
            for marker in test["markers"]:
                marker_counts[marker] = marker_counts.get(marker, 0) + 1
            prefix = f"{test['class']}::" if test["class"] else ""
            qual = f"{entry['path']}::{prefix}{test['name']}"
            for category in test["categories"]:
                category_counts[category] += 1
                category_tests[category].append(qual)
    return {
        "files": files,
        "test_count": test_total,
        "fixture_count": fixture_total,
        "marker_counts": dict(sorted(marker_counts.items())),
        "category_counts": category_counts,
        "category_tests": category_tests,
        "errors": [f["path"] for f in files if f["error"]],
    }
