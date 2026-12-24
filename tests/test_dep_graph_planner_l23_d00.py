import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_d00 import (
    build_graph_from_sources,
    module_name_for_path,
    scan_source_tree,
)
from repo_ready.dep_graph_planner_l23_d00 import (
    changed_paths_to_modules,
    find_cycles,
    impacted_modules,
    impacted_waves,
    plan_waves,
    strongly_connected_components,
    summarize,
    to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/base.py": "",
    "app/left.py": "from app import base\n",
    "app/right.py": "import app.base\n",
    "app/top.py": "from app import left, right\n",
}


class TestModuleNames(unittest.TestCase):
    def test_module_and_package_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), ("pkg.mod", False))
        self.assertEqual(module_name_for_path("./pkg/sub/__init__.py"), ("pkg.sub", True))
        self.assertEqual(module_name_for_path("pkg\\mod.py"), ("pkg.mod", False))

    def test_rejects_non_python_paths(self) -> None:
        with self.assertRaises(ValueError):
            module_name_for_path("pkg/readme.md")
        with self.assertRaises(ValueError):
            module_name_for_path("__init__.py")


class TestExtraction(unittest.TestCase):
    def test_diamond_edges(self) -> None:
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
        self.assertEqual(graph.parse_errors, ())

    def test_relative_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from .core import run\n",
                "pkg/core.py": "from . import util\nfrom .sub.deep import thing\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "from .. import util\n",
                "pkg/sub/deep.py": "from ..core import run\nfrom . import missing\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.sub.deep", "pkg.util"))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.deep"], ("pkg.core", "pkg.sub"))

    def test_relative_import_beyond_top_level_is_ignored(self) -> None:
        graph = build_graph_from_sources({"pkg/mod.py": "from ... import x\n", "x.py": ""})
        self.assertEqual(graph.edges["pkg.mod"], ())

    def test_external_self_and_local_scope_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": (
                    "import os\nimport json.decoder\nimport pkg.a\n"
                    "def f():\n    from pkg.b import name\n    return name\n"
                ),
                "pkg/b.py": "from pkg import *\nimport pkg.b.missing\n",
            }
        )
        self.assertEqual(graph.edges["pkg.a"], ("pkg.b",))
        self.assertEqual(graph.edges["pkg.b"], ("pkg",))

    def test_syntax_error_becomes_isolated_node(self) -> None:
        graph = build_graph_from_sources(
            {"good.py": "import broken\n", "broken.py": "def oops(:\n    pass\n"}
        )
        self.assertEqual(graph.parse_errors, ("broken.py",))
        self.assertEqual(graph.edges, {"broken": (), "good": ("broken",)})

    def test_module_file_wins_over_package_duplicate(self) -> None:
        graph = build_graph_from_sources({"pkg/__init__.py": "", "pkg.py": ""})
        self.assertEqual(graph.modules, {"pkg": "pkg.py"})

    def test_scan_source_tree_skips_hidden_and_cache_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "__init__.py").write_text("")
            (root / "pkg" / "a.py").write_text("from . import b\n")
            (root / "pkg" / "b.py").write_text("x = (\n")
            (root / "pkg" / "__pycache__").mkdir()
            (root / "pkg" / "__pycache__" / "c.py").write_text("")
            (root / ".hidden").mkdir()
            (root / ".hidden" / "d.py").write_text("")
            (root / "pkg" / "latin.py").write_bytes(b"\xff\xfe\x00")
            graph = scan_source_tree(root)
        self.assertEqual(sorted(graph.modules), ["pkg", "pkg.a", "pkg.b", "pkg.latin"])
        self.assertEqual(graph.edges["pkg.a"], ("pkg.b",))
        self.assertEqual(graph.parse_errors, ("pkg/b.py", "pkg/latin.py"))

    def test_scan_source_tree_requires_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NotADirectoryError):
                scan_source_tree(Path(tmp) / "missing")


class TestCycles(unittest.TestCase):
    def test_no_cycles_in_diamond(self) -> None:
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
        self.assertEqual(
            strongly_connected_components(graph), [["a"], ["b", "c"], ["self"], ["x", "y", "z"]]
        )

    def test_cycles_independent_of_insertion_order(self) -> None:
        forward = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["a"]}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(find_cycles(forward), find_cycles(backward))

    def test_cycle_from_relative_imports(self) -> None:
        graph = build_graph_from_sources(
            {"pkg/__init__.py": "", "pkg/a.py": "from . import b\n", "pkg/b.py": "from .a import f\n"}
        )
        self.assertEqual(find_cycles(graph.edges), [["pkg.a", "pkg.b"]])


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        waves = plan_waves(build_graph_from_sources(DIAMOND).edges)
        self.assertEqual(waves, [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])

    def test_waves_are_sorted_and_include_implicit_nodes(self) -> None:
        self.assertEqual(plan_waves({"m": ["b", "a"], "c": []}), [["a", "b", "c"], ["m"]])

    def test_cycle_members_share_a_wave(self) -> None:
        graph = {"base": [], "a": ["b", "base"], "b": ["a"], "top": ["a"]}
        self.assertEqual(plan_waves(graph), [["base"], ["a", "b"], ["top"]])

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources(DIAMOND)

    def test_transitive_impact_from_base(self) -> None:
        impacted = impacted_modules(self.graph.edges, ["app.base"])
        self.assertEqual(impacted, ["app.base", "app.left", "app.right", "app.top"])
        self.assertEqual(
            impacted_waves(self.graph.edges, impacted),
            [["app.base"], ["app.left", "app.right"], ["app.top"]],
        )

    def test_impact_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph.edges, ["app.left"]), ["app.left", "app.top"])
        self.assertEqual(impacted_modules(self.graph.edges, ["app.top"]), ["app.top"])

    def test_impact_through_cycle(self) -> None:
        graph = {"a": ["b"], "b": ["a"], "c": ["b"], "d": []}
        self.assertEqual(impacted_modules(graph, ["a"]), ["a", "b", "c"])

    def test_changed_paths_mapping_ignores_unknown(self) -> None:
        modules = changed_paths_to_modules(
            self.graph, ["./app/left.py", "app\\right.py", "README.md", "other/x.py"]
        )
        self.assertEqual(modules, ["app.left", "app.right"])
        self.assertEqual(impacted_modules(self.graph.edges, ["unknown"]), [])


class TestSummary(unittest.TestCase):
    def test_summary_and_json(self) -> None:
        sources = dict(DIAMOND, **{"app/bad.py": "import (\n"})
        graph = build_graph_from_sources(sources)
        summary = summarize(graph, ["app/left.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(
            summary["waves"], [["app", "app.bad", "app.base"], ["app.left", "app.right"], ["app.top"]]
        )
        self.assertEqual(summary["impacted_modules"], ["app.left", "app.top"])
        self.assertEqual(summary["impacted_waves"], [["app.left"], ["app.top"]])
        self.assertEqual(summary["parse_errors"], ["app/bad.py"])

        text = to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, to_json(summarize(build_graph_from_sources(sources), ["app/left.py"])))

    def test_summary_without_changes(self) -> None:
        summary = summarize(build_graph_from_sources({"a.py": "import b\n", "b.py": "import a\n"}))
        self.assertEqual(summary["cycles"], [["a", "b"]])
        self.assertEqual(summary["waves"], [["a", "b"]])
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])


if __name__ == "__main__":
    unittest.main()
