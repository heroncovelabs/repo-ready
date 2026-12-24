import ast
import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_c00 import build_dependency_graph, extract_imports, module_name
from repo_ready.dep_graph_planner_l23_c00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    plan_waves,
    summary_to_json,
)


class RepoTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def write(self, rel: str, text: str = "") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path


class TestModuleName(unittest.TestCase):
    def test_maps_paths_to_dotted_names(self) -> None:
        self.assertEqual(module_name("pkg/core.py"), "pkg.core")
        self.assertEqual(module_name("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name("top.py"), "top")

    def test_rejects_non_modules(self) -> None:
        self.assertIsNone(module_name("README.md"))
        self.assertIsNone(module_name("my-pkg/core.py"))
        self.assertIsNone(module_name("__init__.py"))


class TestExtractImports(unittest.TestCase):
    known = {"pkg", "pkg.a", "pkg.b", "pkg.sub", "pkg.sub.c"}

    def extract(self, source: str, module: str, *, is_package: bool = False) -> set:
        tree = ast.parse(textwrap.dedent(source))
        return extract_imports(tree, module, is_package=is_package, known=self.known)

    def test_relative_imports(self) -> None:
        source = """\
            from . import missing
            from .. import b
        """
        self.assertEqual(self.extract(source, "pkg.sub.c"), {"pkg.sub", "pkg.b"})
        self.assertEqual(self.extract("from . import a\nfrom .sub import c\n", "pkg.b"), {"pkg.a", "pkg.sub.c"})

    def test_relative_import_from_package_init(self) -> None:
        self.assertEqual(self.extract("from .a import thing\n", "pkg", is_package=True), {"pkg.a"})
        self.assertEqual(self.extract("from . import c\n", "pkg.sub", is_package=True), {"pkg.sub.c"})

    def test_relative_import_beyond_top_level_is_ignored(self) -> None:
        self.assertEqual(self.extract("from ... import a\n", "pkg.b"), set())

    def test_absolute_package_local_imports(self) -> None:
        source = """\
            import os
            import pkg.sub.c as c
            from pkg import a, helper
            from pkg.b import name

            def lazy():
                import pkg.sub
        """
        self.assertEqual(self.extract(source, "pkg.a"), {"pkg", "pkg.b", "pkg.sub", "pkg.sub.c"})

    def test_star_import_and_self_import(self) -> None:
        self.assertEqual(self.extract("from pkg.b import *\nimport pkg.a\n", "pkg.a"), {"pkg.b"})


class TestBuildDependencyGraph(RepoTestCase):
    def test_diamond_graph(self) -> None:
        self.write("src/app/__init__.py")
        self.write("src/app/top.py", "from . import left, right\n")
        self.write("src/app/left.py", "from .base import X\n")
        self.write("src/app/right.py", "import app.base\n")
        self.write("src/app/base.py", "X = 1\n")
        graph = build_dependency_graph(self.root, package_dir="src")
        self.assertEqual(
            graph.edges,
            {
                "app": (),
                "app.base": (),
                "app.left": ("app.base",),
                "app.right": ("app.base",),
                "app.top": ("app.left", "app.right"),
            },
        )
        self.assertEqual(graph.modules["app.top"], "src/app/top.py")
        self.assertEqual(plan_waves(graph.edges), [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])
        self.assertEqual(find_cycles(graph.edges), [])

    def test_syntax_errors_are_reported_and_skipped(self) -> None:
        self.write("pkg/__init__.py")
        self.write("pkg/good.py", "from . import broken\n")
        self.write("pkg/broken.py", "def oops(:\n")
        graph = build_dependency_graph(self.root)
        self.assertEqual(graph.parse_errors, ("pkg/broken.py",))
        self.assertNotIn("pkg.broken", graph.modules)
        self.assertEqual(graph.edges["pkg.good"], ("pkg",))

    def test_skips_hidden_and_cache_directories(self) -> None:
        self.write("pkg/__init__.py")
        self.write("pkg/__pycache__/junk.py", "import pkg\n")
        self.write(".venv/lib.py", "import pkg\n")
        graph = build_dependency_graph(self.root)
        self.assertEqual(list(graph.modules), ["pkg"])

    def test_missing_source_directory_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_dependency_graph(self.root, package_dir="missing")


class TestCycles(unittest.TestCase):
    def test_canonical_sorted_components(self) -> None:
        edges = {
            "z": ["y"],
            "y": ["x"],
            "x": ["z", "a"],
            "c": ["b"],
            "b": ["c"],
            "a": [],
            "self": ["self"],
        }
        self.assertEqual(find_cycles(edges), [["b", "c"], ["self"], ["x", "y", "z"]])

    def test_order_independent(self) -> None:
        forward = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["a"]}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(find_cycles(forward), find_cycles(backward))
        self.assertEqual(find_cycles(forward), [["a", "b", "c"]])

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"app": ["a"], "a": ["b"], "b": ["a", "base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["a", "b"], ["app"]])


class TestWaves(unittest.TestCase):
    def test_waves_are_sorted_and_include_unlisted_dependencies(self) -> None:
        edges = {"m": ["lib"], "c": ["lib"], "b": [], "a": ["m", "c"]}
        self.assertEqual(plan_waves(edges), [["b", "lib"], ["c", "m"], ["a"]])

    def test_restricted_to_subset(self) -> None:
        edges = {"top": ["mid"], "mid": ["base"], "other": ["base"], "base": []}
        self.assertEqual(plan_waves(edges, only=["top", "base", "unknown"]), [["base", "top"]])
        self.assertEqual(plan_waves(edges, only=["top", "mid"]), [["mid"], ["top"]])

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])


class TestImpact(RepoTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("pkg/__init__.py")
        self.write("pkg/base.py")
        self.write("pkg/util.py", "from .base import thing\n")
        self.write("pkg/service.py", "from pkg import util\n")
        self.write("pkg/api.py", "from . import service\n")
        self.write("pkg/unrelated.py", "import pkg\n")
        self.graph = build_dependency_graph(self.root)

    def test_transitive_dependents(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["pkg/base.py"]),
            ["pkg.api", "pkg.base", "pkg.service", "pkg.util"],
        )

    def test_leaf_change_only_impacts_itself(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["pkg/api.py"]), ["pkg.api"])

    def test_path_forms_and_unknown_paths(self) -> None:
        changed = ["./pkg/service.py", str(self.root / "pkg" / "service.py"), "README.md", "pkg/missing.py"]
        self.assertEqual(impacted_modules(self.graph, changed), ["pkg.api", "pkg.service"])
        self.assertEqual(impacted_modules(self.graph, []), [])

    def test_package_init_change(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["pkg/__init__.py"]), ["pkg", "pkg.unrelated"])

    def test_summary_and_json(self) -> None:
        summary = build_summary(self.graph, ["pkg/util.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(
            summary["waves"],
            [["pkg", "pkg.base"], ["pkg.unrelated", "pkg.util"], ["pkg.service"], ["pkg.api"]],
        )
        self.assertEqual(summary["impacted_modules"], ["pkg.api", "pkg.service", "pkg.util"])
        self.assertEqual(summary["impacted_waves"], [["pkg.util"], ["pkg.service"], ["pkg.api"]])
        self.assertEqual(summary["parse_errors"], [])
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(build_summary(build_dependency_graph(self.root), ["pkg/util.py"])))


if __name__ == "__main__":
    unittest.main()
