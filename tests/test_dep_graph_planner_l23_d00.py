import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_d00 import (
    build_graph,
    build_graph_from_sources,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_d00 import (
    find_cycles,
    impacted_modules,
    impacted_waves,
    summarize,
    summary_to_json,
    topological_waves,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/base.py": "import os\n",
    "app/left.py": "from app import base\n",
    "app/right.py": "import app.base\n",
    "app/top.py": "from app.left import thing\nfrom app import right\n",
}


class TestExtraction(unittest.TestCase):
    def test_module_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("./pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for_path("pkg\\mod.py"), "pkg.mod")

    def test_diamond_edges(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(graph.edges["app.base"], ())
        self.assertEqual(graph.edges["app.left"], ("app.base",))
        self.assertEqual(graph.edges["app.right"], ("app.base",))
        self.assertEqual(graph.edges["app.top"], ("app.left", "app.right"))
        self.assertEqual(graph.edges["app"], ())

    def test_relative_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from . import core\n",
                "pkg/core.py": "from .util import helper\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "from .. import util\n",
                "pkg/sub/leaf.py": "from ..core import x\nfrom . import sibling\nfrom .... import nowhere\n",
                "pkg/sub/sibling.py": "from pkg.sub import *\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.leaf"], ("pkg.core", "pkg.sub.sibling"))
        self.assertEqual(graph.edges["pkg.sub.sibling"], ("pkg.sub",))

    def test_external_self_and_nested_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "a.py": "import json\nimport a\ndef f():\n    import b.missing\n",
                "b.py": "",
            }
        )
        self.assertEqual(graph.edges["a"], ("b",))

    def test_syntax_error_is_reported_and_kept_as_node(self) -> None:
        graph = build_graph_from_sources({"bad.py": "def (:\n", "good.py": "import bad\n"})
        self.assertEqual(graph.syntax_errors, ("bad.py",))
        self.assertEqual(graph.edges, {"bad": (), "good": ("bad",)})

    def test_build_graph_scans_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in DIAMOND.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text, encoding="utf-8")
            (root / "app" / "__pycache__").mkdir()
            (root / "app" / "__pycache__" / "cached.py").write_text("", encoding="utf-8")
            (root / "app" / "broken.py").write_bytes(b"\xff\xfe")
            graph = build_graph(root)
        self.assertEqual(graph.edges, build_graph_from_sources(DIAMOND).edges | {"app.broken": ()})
        self.assertEqual(graph.syntax_errors, ("app/broken.py",))
        self.assertEqual(graph.modules["app"], "app/__init__.py")

    def test_build_graph_rejects_missing_root(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_graph("/nonexistent/dep-graph-root")


class TestPlanner(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            topological_waves(graph.edges),
            [["app", "app.base"], ["app.left", "app.right"], ["app.top"]],
        )
        self.assertEqual(find_cycles(graph.edges), [])

    def test_waves_are_independent_of_input_order(self) -> None:
        edges = {"d": ["b", "c"], "c": ["a"], "b": ["a"], "a": []}
        reordered = {key: list(reversed(edges[key])) for key in reversed(list(edges))}
        self.assertEqual(topological_waves(edges), [["a"], ["b", "c"], ["d"]])
        self.assertEqual(topological_waves(reordered), topological_waves(edges))

    def test_cycles_are_canonical(self) -> None:
        edges = {"z": ["y"], "y": ["x"], "x": ["z"], "c": ["b"], "b": ["c"], "solo": ["solo"]}
        self.assertEqual(find_cycles(edges), [["b", "c"], ["x", "y", "z"]])

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"base": [], "a": ["b", "base"], "b": ["a"], "top": ["a"]}
        self.assertEqual(topological_waves(edges), [["base"], ["a", "b"], ["top"]])

    def test_dependency_only_nodes_are_included(self) -> None:
        self.assertEqual(topological_waves({"a": ["b"]}), [["b"], ["a"]])

    def test_transitive_impact(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            impacted_modules(graph, ["app/base.py"]),
            ["app.base", "app.left", "app.right", "app.top"],
        )
        self.assertEqual(impacted_modules(graph, ["./app/left.py"]), ["app.left", "app.top"])
        self.assertEqual(impacted_modules(graph, ["app/top.py", "docs/readme.md"]), ["app.top"])
        self.assertEqual(impacted_modules(graph, []), [])

    def test_impacted_waves(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            impacted_waves(graph, ["app/base.py"]),
            [["app.base"], ["app.left", "app.right"], ["app.top"]],
        )
        self.assertEqual(impacted_waves(graph, ["app/right.py"]), [["app.right"], ["app.top"]])

    def test_impact_through_cycle(self) -> None:
        graph = build_graph_from_sources(
            {"a.py": "import b\n", "b.py": "import a\n", "c.py": "import a\n", "d.py": ""}
        )
        self.assertEqual(impacted_modules(graph, ["b.py"]), ["a", "b", "c"])
        self.assertEqual(impacted_waves(graph, ["b.py"]), [["a", "b"], ["c"]])

    def test_summary_and_json(self) -> None:
        graph = build_graph_from_sources(DIAMOND | {"app/bad.py": "x = (\n"})
        summary = summarize(graph, ["app/left.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(
            summary["waves"],
            [["app", "app.bad", "app.base"], ["app.left", "app.right"], ["app.top"]],
        )
        self.assertEqual(summary["impacted_modules"], ["app.left", "app.top"])
        self.assertEqual(summary["syntax_errors"], ["app/bad.py"])
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(summarize(graph, ["app/left.py"])))


if __name__ == "__main__":
    unittest.main()
