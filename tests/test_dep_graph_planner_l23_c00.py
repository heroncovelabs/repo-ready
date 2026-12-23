import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_c00 import (
    build_dependency_graph,
    build_graph_from_sources,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_c00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    plan_waves,
    strongly_connected_components,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/base.py": "import os\n",
    "app/left.py": "from app import base\n",
    "app/right.py": "from . import base\n",
    "app/top.py": "from .left import thing\nfrom .right import other\n",
}


class TestAstExtraction(unittest.TestCase):
    def test_module_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("./pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for_path("top.py"), "top")

    def test_diamond_edges_ignore_external_imports(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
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

    def test_relative_imports_resolve_from_packages_and_modules(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from .sub import helper\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "from .. import util\n",
                "pkg/sub/helper.py": "from ..util import thing\nfrom . import missing\n",
                "pkg/sub/deep.py": "def f():\n    from ...pkg import util\n    from .... import nowhere\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.sub.helper",))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.helper"], ("pkg.sub", "pkg.util"))
        self.assertEqual(graph.edges["pkg.sub.deep"], ())

    def test_package_local_absolute_imports_pick_longest_module(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": "import pkg.b.c\nfrom pkg.b import name\nimport pkg.a\n",
                "pkg/b/__init__.py": "",
                "pkg/b/c.py": "",
            }
        )
        self.assertEqual(graph.edges["pkg.a"], ("pkg.b", "pkg.b.c"))

    def test_syntax_errors_are_reported_without_edges(self) -> None:
        graph = build_graph_from_sources({"ok.py": "import broken\n", "broken.py": "def (:\n"})
        self.assertEqual(graph.syntax_errors, ("broken.py",))
        self.assertEqual(graph.edges, {"broken": (), "ok": ("broken",)})

    def test_build_from_directory_skips_hidden_and_cache_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in DIAMOND.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            (root / ".hidden").mkdir()
            (root / ".hidden" / "x.py").write_text("import app\n", encoding="utf-8")
            (root / "app" / "__pycache__").mkdir()
            (root / "app" / "__pycache__" / "y.py").write_text("", encoding="utf-8")
            graph = build_dependency_graph(root)
        self.assertEqual(graph, build_graph_from_sources(DIAMOND))

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_dependency_graph("/nonexistent/dep-graph-root")


class TestPlanner(unittest.TestCase):
    def test_diamond_waves_are_sorted(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            plan_waves(graph.edges),
            [["app", "app.base"], ["app.left", "app.right"], ["app.top"]],
        )
        self.assertEqual(find_cycles(graph.edges), [])

    def test_cycles_are_canonical_and_scheduled_together(self) -> None:
        edges = {"c": ["b"], "b": ["a"], "a": ["c"], "d": ["a"], "e": ["e"], "f": ["g"], "g": ["f", "d"]}
        self.assertEqual(find_cycles(edges), [["a", "b", "c"], ["e"], ["f", "g"]])
        self.assertEqual(plan_waves(edges), [["a", "b", "c", "e"], ["d"], ["f", "g"]])
        self.assertEqual(
            strongly_connected_components(edges),
            [["a", "b", "c"], ["d"], ["e"], ["f", "g"]],
        )

    def test_results_do_not_depend_on_input_order(self) -> None:
        edges = {"z": ["y", "x"], "y": ["w"], "x": ["w"], "w": []}
        reordered = dict(reversed(list(edges.items())))
        self.assertEqual(plan_waves(edges), plan_waves(reordered))
        self.assertEqual(plan_waves(edges), [["w"], ["x", "y"], ["z"]])

    def test_dependencies_missing_from_keys_are_nodes(self) -> None:
        self.assertEqual(plan_waves({"a": ["b"]}), [["b"], ["a"]])

    def test_transitive_impact(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            impacted_modules(graph, ["app/base.py"]),
            ["app.base", "app.left", "app.right", "app.top"],
        )
        self.assertEqual(impacted_modules(graph, ["./app/left.py"]), ["app.left", "app.top"])
        self.assertEqual(impacted_modules(graph, ["README.md", "app/top.py"]), ["app.top"])
        self.assertEqual(impacted_modules(graph, []), [])

    def test_impact_through_cycle(self) -> None:
        graph = build_graph_from_sources(
            {"a.py": "import b\n", "b.py": "import a\n", "c.py": "import b\n", "d.py": ""}
        )
        self.assertEqual(impacted_modules(graph, ["a.py"]), ["a", "b", "c"])

    def test_restricted_waves(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            plan_waves(graph.edges, only=["app.top", "app.right"]),
            [["app.right"], ["app.top"]],
        )

    def test_summary_and_json(self) -> None:
        sources = dict(DIAMOND, **{"app/base.py": "from . import top\n", "bad.py": "x = (\n"})
        graph = build_graph_from_sources(sources)
        summary = build_summary(graph, ["app/right.py"])
        self.assertEqual(
            summary,
            {
                "node_count": 6,
                "edge_count": 5,
                "cycles": [["app.base", "app.left", "app.right", "app.top"]],
                "waves": [["app", "app.base", "app.left", "app.right", "app.top", "bad"]],
                "impacted_modules": ["app.base", "app.left", "app.right", "app.top"],
                "impacted_waves": [["app.base", "app.left", "app.right", "app.top"]],
                "syntax_errors": ["bad.py"],
            },
        )
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(build_summary(graph, ["app/right.py"])))
        self.assertTrue(text.endswith("\n"))
        self.assertLess(text.index('"cycles"'), text.index('"node_count"'))

    def test_empty_graph_summary(self) -> None:
        summary = build_summary(build_graph_from_sources({}))
        self.assertEqual(summary["node_count"], 0)
        self.assertEqual(summary["waves"], [])
        self.assertEqual(json.loads(summary_to_json(summary))["impacted_modules"], [])


if __name__ == "__main__":
    unittest.main()
