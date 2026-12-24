import ast
import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_b00 import (
    ImportGraph,
    build_import_graph,
    extract_import_candidates,
    module_name_for_path,
    resolve_relative,
)
from repo_ready.dep_graph_planner_l23_b00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    plan_waves,
    summary_to_json,
)


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str = "") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")


class TestModuleNames(unittest.TestCase):
    def test_plain_module_and_package(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), ("pkg.mod", False))
        self.assertEqual(module_name_for_path("pkg/__init__.py"), ("pkg", True))
        self.assertEqual(module_name_for_path("top.py"), ("top", False))

    def test_resolve_relative(self) -> None:
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 1, "x"), "pkg.sub.x")
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 2, None), "pkg")
        self.assertEqual(resolve_relative("pkg.sub", True, 1, "x"), "pkg.sub.x")
        self.assertEqual(resolve_relative("pkg.sub", True, 2, "y.z"), "pkg.y.z")
        self.assertIsNone(resolve_relative("pkg.sub.mod", False, 3, "x"))
        self.assertIsNone(resolve_relative("top", False, 1, "x"))

    def test_candidates_are_longest_first(self) -> None:
        tree = ast.parse("import a.b.c\nfrom .m import n\nfrom . import *\n")
        self.assertEqual(
            extract_import_candidates(tree, "pkg.mod", False),
            [("a.b.c", "a.b", "a"), ("pkg.m.n", "pkg.m", "pkg"), ("pkg",)],
        )


class TestBuildImportGraph(TreeTestCase):
    def test_diamond(self) -> None:
        self.write("app/__init__.py")
        self.write("app/base.py", "import os\n")
        self.write("app/left.py", "from app import base\n")
        self.write("app/right.py", "import app.base\n")
        self.write("app/top.py", "from app.left import thing\nfrom app import right\n")
        graph = build_import_graph(self.root)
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
        self.assertEqual(
            plan_waves(graph.edges), [["app", "app.base"], ["app.left", "app.right"], ["app.top"]]
        )
        self.assertEqual(find_cycles(graph.edges), [])

    def test_relative_imports(self) -> None:
        self.write("pkg/__init__.py", "from .core import Engine\n")
        self.write("pkg/core.py", "from . import util\nfrom .sub.deep import x\n")
        self.write("pkg/util.py")
        self.write("pkg/sub/__init__.py", "from .. import util\n")
        self.write("pkg/sub/deep.py", "from ..core import Engine\nfrom ...outside import y\n")
        graph = build_import_graph(self.root)
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.sub.deep", "pkg.util"))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.deep"], ("pkg.core",))

    def test_external_self_and_nested_imports(self) -> None:
        self.write("mod.py", "import json\nimport mod\n\ndef f():\n    import helper\n")
        self.write("helper.py")
        graph = build_import_graph(self.root)
        self.assertEqual(graph.edges, {"helper": (), "mod": ("helper",)})

    def test_syntax_error_is_reported_without_edges(self) -> None:
        self.write("good.py", "import broken\n")
        self.write("broken.py", "def oops(:\n")
        graph = build_import_graph(self.root)
        self.assertEqual(graph.syntax_errors, ("broken.py",))
        self.assertEqual(graph.edges, {"broken": (), "good": ("broken",)})

    def test_skips_hidden_and_cache_dirs(self) -> None:
        self.write("a.py")
        self.write(".venv/b.py")
        self.write("__pycache__/c.py")
        self.assertEqual(sorted(build_import_graph(self.root).modules), ["a"])

    def test_missing_root(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_import_graph(self.root / "missing")


class TestCycles(unittest.TestCase):
    def test_canonical_sorted_components(self) -> None:
        edges = {"z": ["y"], "y": ["x"], "x": ["z"], "b": ["a"], "a": ["b"], "solo": ["solo"], "free": []}
        self.assertEqual(find_cycles(edges), [["a", "b"], ["solo"], ["x", "y", "z"]])

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        first = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["a"]}
        second = dict(reversed(list(first.items())))
        self.assertEqual(find_cycles(first), find_cycles(second))
        self.assertEqual(plan_waves(first), plan_waves(second))

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"base": [], "a": ["b", "base"], "b": ["a"], "top": ["a"]}
        self.assertEqual(plan_waves(edges), [["base"], ["a", "b"], ["top"]])

    def test_cycles_from_source_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "one.py").write_text("import two\n", encoding="utf-8")
            (root / "two.py").write_text("from one import f\n", encoding="utf-8")
            self.assertEqual(find_cycles(build_import_graph(root).edges), [["one", "two"]])


class TestWaves(unittest.TestCase):
    def test_lexicographic_order_within_waves(self) -> None:
        edges = {"zeta": [], "alpha": [], "mid": ["zeta", "alpha"], "beta": ["alpha"]}
        self.assertEqual(plan_waves(edges), [["alpha", "zeta"], ["beta", "mid"]])

    def test_dependencies_only_targets_become_nodes(self) -> None:
        self.assertEqual(plan_waves({"a": ["ext"]}), [["ext"], ["a"]])

    def test_restricted_plan(self) -> None:
        edges = {"a": [], "b": ["a"], "c": ["b"]}
        self.assertEqual(plan_waves(edges, only=["c", "b"]), [["b"], ["c"]])

    def test_empty(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = ImportGraph(
            modules={
                "base": "base.py",
                "mid": "mid.py",
                "pkg": "pkg/__init__.py",
                "top": "top.py",
                "other": "other.py",
            },
            edges={"base": (), "mid": ("base",), "pkg": ("mid",), "top": ("pkg",), "other": ()},
        )

    def test_transitive_impact(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["base.py"]), ["base", "mid", "pkg", "top"])

    def test_impact_of_leaf_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["top.py"]), ["top"])

    def test_path_normalization_and_unknown_paths(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["./pkg/__init__.py", "README.md", "other.py"]),
            ["other", "pkg", "top"],
        )
        self.assertEqual(impacted_modules(self.graph, ["pkg\\__init__.py"]), ["pkg", "top"])
        self.assertEqual(impacted_modules(self.graph, []), [])

    def test_impact_through_cycle(self) -> None:
        graph = ImportGraph(
            modules={"a": "a.py", "b": "b.py", "c": "c.py"},
            edges={"a": ("b",), "b": ("a",), "c": ("a",)},
        )
        self.assertEqual(impacted_modules(graph, ["b.py"]), ["a", "b", "c"])


class TestSummary(TreeTestCase):
    def test_summary_and_json(self) -> None:
        self.write("lib/__init__.py")
        self.write("lib/core.py")
        self.write("lib/api.py", "from .core import run\n")
        self.write("lib/cli.py", "from . import api\n")
        self.write("lib/bad.py", "class (:\n")
        summary = build_summary(build_import_graph(self.root), ["lib/core.py"])
        self.assertEqual(
            summary,
            {
                "node_count": 5,
                "edge_count": 2,
                "cycles": [],
                "waves": [["lib", "lib.bad", "lib.core"], ["lib.api"], ["lib.cli"]],
                "impacted_modules": ["lib.api", "lib.cli", "lib.core"],
                "impacted_waves": [["lib.core"], ["lib.api"], ["lib.cli"]],
                "syntax_errors": ["lib/bad.py"],
            },
        )
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(dict(reversed(list(summary.items())))))

    def test_summary_without_changes(self) -> None:
        summary = build_summary(ImportGraph(modules={"a": "a.py"}, edges={"a": ()}))
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])
        self.assertEqual(summary["waves"], [["a"]])


if __name__ == "__main__":
    unittest.main()
