"""Tests for repo_ready.dep_graph_ast_l23_b00 and repo_ready.dep_graph_planner_l23_b00."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_b00 import (
    build_dependency_graph,
    build_graph_from_sources,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_b00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    modules_for_paths,
    plan_waves,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/base.py": "import os\n",
    "app/left.py": "from app import base\n",
    "app/right.py": "import app.base\n",
    "app/top.py": "from . import left, right\n",
}


class TestModuleNames(unittest.TestCase):
    def test_module_and_package_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), ("pkg.mod", False))
        self.assertEqual(module_name_for_path("pkg/__init__.py"), ("pkg", True))
        self.assertEqual(module_name_for_path("src/pkg/mod.py", package_dir="src"), ("pkg.mod", False))

    def test_unmapped_paths(self) -> None:
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("__init__.py"))
        self.assertIsNone(module_name_for_path("my-dir/mod.py"))
        self.assertIsNone(module_name_for_path("tests/test_x.py", package_dir="src"))


class TestExtraction(unittest.TestCase):
    def test_diamond_edges(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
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
        self.assertEqual(graph.parse_errors, ())

    def test_relative_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from .core import run\n",
                "pkg/core.py": "from .util import helper\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "from .. import util\n",
                "pkg/sub/leaf.py": "from ..core import run\nfrom . import *\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.leaf"], ("pkg.core", "pkg.sub"))

    def test_relative_import_beyond_top_level_is_ignored(self) -> None:
        graph = build_graph_from_sources({"mod.py": "from . import other\n", "other.py": ""})
        self.assertEqual(graph.edges["mod"], ())

    def test_package_local_attribute_import_resolves_to_longest_module(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/util.py": "",
                "pkg/main.py": "from pkg.util import helper\nimport pkg.util.helper\n",
            }
        )
        self.assertEqual(graph.edges["pkg.main"], ("pkg.util",))

    def test_external_self_and_local_scope_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "a.py": "import json\nimport a\n\ndef f():\n    import b\n",
                "b.py": "",
            }
        )
        self.assertEqual(graph.edges["a"], ("b",))

    def test_syntax_error_is_reported_and_kept_as_node(self) -> None:
        graph = build_graph_from_sources({"good.py": "import bad\n", "bad.py": "def broken(:\n"})
        self.assertEqual(graph.parse_errors, ("bad.py",))
        self.assertEqual(graph.edges["bad"], ())
        self.assertEqual(graph.edges["good"], ("bad",))

    def test_unreadable_source_is_reported(self) -> None:
        graph = build_graph_from_sources({"x.py": None})
        self.assertEqual(graph.parse_errors, ("x.py",))

    def test_package_dir_prefix_and_duplicate_module(self) -> None:
        graph = build_graph_from_sources(
            {"src/pkg.py": "", "src/pkg/__init__.py": "", "tests/t.py": "import pkg\n"},
            package_dir="src",
        )
        self.assertEqual(dict(graph.modules), {"pkg": "src/pkg.py"})

    def test_build_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, source in DIAMOND.items():
                target = root / "src" / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(source, encoding="utf-8")
            (root / "src" / "app" / "__pycache__").mkdir()
            (root / "src" / "app" / "__pycache__" / "cached.py").write_text("", encoding="utf-8")
            (root / "src" / "app" / "latin.py").write_bytes(b"x = '\xff'\n")
            graph = build_dependency_graph(root)
        self.assertEqual(graph.modules["app.top"], "src/app/top.py")
        self.assertNotIn("app.__pycache__.cached", graph.modules)
        self.assertEqual(graph.parse_errors, ("src/app/latin.py",))
        self.assertEqual(graph.edges["app.top"], ("app.left", "app.right"))

    def test_missing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NotADirectoryError):
                build_dependency_graph(tmp)


class TestCycles(unittest.TestCase):
    def test_acyclic_graph_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles(build_graph_from_sources(DIAMOND).edges), [])

    def test_canonical_sorted_components(self) -> None:
        graph = {
            "z": ["y"],
            "y": ["x"],
            "x": ["z"],
            "c": ["b"],
            "b": ["c", "a"],
            "a": [],
            "self": ["self"],
        }
        self.assertEqual(find_cycles(graph), [["b", "c"], ["self"], ["x", "y", "z"]])

    def test_cycles_from_source_imports(self) -> None:
        graph = build_graph_from_sources(
            {"p/__init__.py": "", "p/a.py": "from . import b\n", "p/b.py": "from .a import x\n"}
        )
        self.assertEqual(find_cycles(graph.edges), [["p.a", "p.b"]])

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        forward = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["a"]}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(find_cycles(forward), find_cycles(backward))
        self.assertEqual(plan_waves(forward), plan_waves(backward))


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            plan_waves(graph.edges),
            [["app", "app.base"], ["app.left", "app.right"], ["app.top"]],
        )

    def test_dependencies_only_listed_are_nodes(self) -> None:
        self.assertEqual(plan_waves({"b": ["a"]}), [["a"], ["b"]])

    def test_cycle_members_share_a_wave(self) -> None:
        graph = {"base": [], "x": ["y", "base"], "y": ["x"], "top": ["x"]}
        self.assertEqual(plan_waves(graph), [["base"], ["x", "y"], ["top"]])

    def test_waves_are_lexicographically_sorted(self) -> None:
        graph = {name: [] for name in ["m", "b", "z", "a"]}
        self.assertEqual(plan_waves(graph), [["a", "b", "m", "z"]])

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources(DIAMOND)

    def test_transitive_impact(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph.edges, ["app.base"]),
            ["app.base", "app.left", "app.right", "app.top"],
        )
        self.assertEqual(impacted_modules(self.graph.edges, ["app.left"]), ["app.left", "app.top"])
        self.assertEqual(impacted_modules(self.graph.edges, ["app.top"]), ["app.top"])

    def test_impact_through_cycle(self) -> None:
        graph = {"a": ["b"], "b": ["a"], "c": ["b"], "d": []}
        self.assertEqual(impacted_modules(graph, ["a"]), ["a", "b", "c"])

    def test_unknown_modules_are_ignored(self) -> None:
        self.assertEqual(impacted_modules(self.graph.edges, ["nope"]), [])

    def test_paths_map_to_modules(self) -> None:
        changed = ["./app/left.py", "app\\right.py", "docs/readme.md"]
        self.assertEqual(modules_for_paths(self.graph.modules, changed), ["app.left", "app.right"])


class TestSummary(unittest.TestCase):
    def test_summary_contents(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        summary = build_summary(graph, ["app/left.py"])
        self.assertEqual(
            summary,
            {
                "node_count": 5,
                "edge_count": 4,
                "cycles": [],
                "waves": [["app", "app.base"], ["app.left", "app.right"], ["app.top"]],
                "changed_modules": ["app.left"],
                "impacted_modules": ["app.left", "app.top"],
                "impacted_waves": [["app.left"], ["app.top"]],
                "parse_errors": [],
            },
        )

    def test_summary_without_changes(self) -> None:
        summary = build_summary(build_graph_from_sources({"a.py": "import b\n", "b.py": "import a\n"}))
        self.assertEqual(summary["cycles"], [["a", "b"]])
        self.assertEqual(summary["waves"], [["a", "b"]])
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])

    def test_json_round_trip_is_stable(self) -> None:
        summary = build_summary(build_graph_from_sources(DIAMOND), ["app/base.py"])
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(json.loads(text)))
        self.assertTrue(text.endswith("\n"))
        self.assertLess(text.index('"cycles"'), text.index('"node_count"'))


if __name__ == "__main__":
    unittest.main()
