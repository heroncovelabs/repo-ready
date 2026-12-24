import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_a00 import (
    collect_sources,
    extract_import_graph,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_a00 import (
    find_cycles,
    impacted_modules,
    plan_waves,
    summarize,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/base.py": "import os\n",
    "app/left.py": "from app import base\n",
    "app/right.py": "import app.base\n",
    "app/top.py": "from app.left import thing\nfrom app import right\n",
}


class ModuleNameTests(unittest.TestCase):
    def test_paths_map_to_dotted_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), "pkg.mod")
        self.assertEqual(module_name_for_path("./pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("pkg\\sub\\x.py"), "pkg.sub.x")

    def test_non_modules_are_rejected(self) -> None:
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("my-scripts/run.py"))


class ExtractionTests(unittest.TestCase):
    def test_diamond_edges(self) -> None:
        graph = extract_import_graph(DIAMOND)
        self.assertEqual(
            dict(graph.edges),
            {
                "app": (),
                "app.base": (),
                "app.left": ("app.base",),
                "app.right": ("app.base",),
                "app.top": ("app.left", "app.right"),
            },
        )
        self.assertEqual(graph.modules["app.top"], "app/top.py")
        self.assertEqual(dict(graph.errors), {})

    def test_relative_imports(self) -> None:
        graph = extract_import_graph(
            {
                "pkg/__init__.py": "from . import core\n",
                "pkg/core.py": "from .util import helper\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "",
                "pkg/sub/leaf.py": "from .. import util\nfrom ..core import x\nfrom . import sibling\n",
                "pkg/sub/sibling.py": "from ...outside import y\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.leaf"], ("pkg.core", "pkg.sub.sibling", "pkg.util"))
        self.assertEqual(graph.edges["pkg.sub.sibling"], ())

    def test_package_local_resolution_uses_longest_known_prefix(self) -> None:
        graph = extract_import_graph(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": "import pkg.missing.deep\nfrom pkg import CONSTANT\nimport json\n",
                "pkg/b.py": "from pkg.a import *\nimport pkg.b\n",
            }
        )
        self.assertEqual(graph.edges["pkg.a"], ("pkg",))
        self.assertEqual(graph.edges["pkg.b"], ("pkg.a",))

    def test_syntax_error_is_recorded_without_edges(self) -> None:
        graph = extract_import_graph({"good.py": "import bad\n", "bad.py": "def broken(:\n"})
        self.assertEqual(graph.edges["bad"], ())
        self.assertEqual(graph.edges["good"], ("bad",))
        self.assertEqual(list(graph.errors), ["bad.py"])
        self.assertIn("SyntaxError", graph.errors["bad.py"])

    def test_collect_sources_reads_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "__init__.py").write_text("")
            (root / "pkg" / "mod.py").write_text("from . import other\n")
            (root / "pkg" / "other.py").write_text("")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "junk.py").write_text("")
            sources = collect_sources(root)
        self.assertEqual(sorted(sources), ["pkg/__init__.py", "pkg/mod.py", "pkg/other.py"])
        self.assertEqual(extract_import_graph(sources).edges["pkg.mod"], ("pkg.other",))


class CycleTests(unittest.TestCase):
    def test_cycles_are_canonical(self) -> None:
        edges = {"c": ["a"], "a": ["b"], "b": ["c"], "z": ["y"], "y": ["z"], "solo": ["solo"], "free": []}
        self.assertEqual(find_cycles(edges), [["a", "b", "c"], ["solo"], ["y", "z"]])

    def test_cycles_independent_of_input_order(self) -> None:
        forward = {"a": ["b"], "b": ["a", "c"], "c": []}
        backward = {"c": [], "b": ["c", "a"], "a": ["b"]}
        self.assertEqual(find_cycles(forward), find_cycles(backward))

    def test_acyclic_graph_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles(extract_import_graph(DIAMOND).edges), [])


class WaveTests(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        waves = plan_waves(extract_import_graph(DIAMOND).edges)
        self.assertEqual(waves, [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"a": ["b"], "b": ["a", "base"], "base": [], "top": ["a"]}
        self.assertEqual(plan_waves(edges), [["base"], ["a", "b"], ["top"]])

    def test_waves_cover_dependencies_missing_from_keys(self) -> None:
        self.assertEqual(plan_waves({"x": iter(["y"])}), [["y"], ["x"]])

    def test_restricted_waves(self) -> None:
        edges = extract_import_graph(DIAMOND).edges
        self.assertEqual(plan_waves(edges, only=["app.top", "app.left"]), [["app.left"], ["app.top"]])


class ImpactTests(unittest.TestCase):
    def test_transitive_impact(self) -> None:
        graph = extract_import_graph(DIAMOND)
        self.assertEqual(
            impacted_modules(graph, ["app/base.py"]),
            ["app.base", "app.left", "app.right", "app.top"],
        )
        self.assertEqual(impacted_modules(graph, ["./app/left.py"]), ["app.left", "app.top"])

    def test_impact_is_minimal_and_ignores_unknown_paths(self) -> None:
        graph = extract_import_graph(DIAMOND)
        self.assertEqual(impacted_modules(graph, ["app/top.py", "docs/index.md"]), ["app.top"])
        self.assertEqual(impacted_modules(graph, []), [])

    def test_impact_through_cycle(self) -> None:
        graph = extract_import_graph({"a.py": "import b\n", "b.py": "import a\n", "c.py": "import b\n", "d.py": ""})
        self.assertEqual(impacted_modules(graph, ["a.py"]), ["a", "b", "c"])


class SummaryTests(unittest.TestCase):
    def test_summary_fields(self) -> None:
        graph = extract_import_graph({**DIAMOND, "app/broken.py": "import (\n"})
        summary = summarize(graph, ["app/right.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["app", "app.base", "app.broken"], ["app.left", "app.right"], ["app.top"]])
        self.assertEqual(summary["impacted_modules"], ["app.right", "app.top"])
        self.assertEqual(summary["impacted_waves"], [["app.right"], ["app.top"]])
        self.assertEqual(list(summary["syntax_errors"]), ["app/broken.py"])

    def test_json_round_trip_is_stable(self) -> None:
        graph = extract_import_graph({"a.py": "import b\n", "b.py": "import a\n"})
        text = summary_to_json(summarize(graph, ["b.py"]))
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text)["cycles"], [["a", "b"]])
        self.assertEqual(json.loads(text)["waves"], [["a", "b"]])
        reordered = extract_import_graph({"b.py": "import a\n", "a.py": "import b\n"})
        self.assertEqual(summary_to_json(summarize(reordered, ["b.py"])), text)


if __name__ == "__main__":
    unittest.main()
