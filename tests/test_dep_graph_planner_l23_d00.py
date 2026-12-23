import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_d00 import (
    ModuleGraph,
    build_module_graph,
    build_module_graph_from_sources,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_d00 import (
    build_summary,
    changed_paths_to_modules,
    find_cycles,
    impacted_modules,
    impacted_modules_for_paths,
    impacted_waves,
    plan_waves,
    strongly_connected_components,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/base.py": "VALUE = 1\n",
    "app/left.py": "from app import base\n",
    "app/right.py": "from .base import VALUE\n",
    "app/top.py": "from . import left, right\n",
}


class TestModuleNames(unittest.TestCase):
    def test_paths_map_to_dotted_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/__init__.py"), ("pkg", True))
        self.assertEqual(module_name_for_path("pkg/sub/mod.py"), ("pkg.sub.mod", False))
        self.assertEqual(module_name_for_path("./top.py"), ("top", False))

    def test_invalid_paths_are_rejected(self) -> None:
        for path in ("README.md", "/abs/mod.py", "../x.py", "bad-name/mod.py", "__init__.py"):
            self.assertIsNone(module_name_for_path(path), path)


class TestExtraction(unittest.TestCase):
    def test_diamond_edges(self) -> None:
        graph = build_module_graph_from_sources(DIAMOND)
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
        self.assertEqual(graph.node_count, 5)
        self.assertEqual(graph.edge_count, 4)
        self.assertEqual(graph.parse_errors, ())

    def test_relative_imports_at_several_levels(self) -> None:
        graph = build_module_graph_from_sources(
            {
                "pkg/__init__.py": "from .core import run\n",
                "pkg/core.py": "",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "from .. import util\n",
                "pkg/sub/leaf.py": "from ..core import run\nfrom . import helper\nfrom ...outside import x\n",
                "pkg/sub/helper.py": "",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.leaf"], ("pkg.core", "pkg.sub.helper"))

    def test_package_local_and_external_imports(self) -> None:
        graph = build_module_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": (
                    "import os\nimport json as j\nimport pkg.b\nfrom pkg.c import func\n"
                    "from pkg import *\n"
                    "def f():\n    import pkg.d.missing\n"
                ),
                "pkg/b.py": "import pkg.b\n",
                "pkg/c.py": "",
                "pkg/d.py": "",
            }
        )
        self.assertEqual(graph.edges["pkg.a"], ("pkg", "pkg.b", "pkg.c", "pkg.d"))
        self.assertEqual(graph.edges["pkg.b"], ())

    def test_syntax_error_is_reported_and_isolated(self) -> None:
        graph = build_module_graph_from_sources(
            {"pkg/__init__.py": "", "pkg/bad.py": "def broken(:\n", "pkg/ok.py": "from . import bad\n"}
        )
        self.assertEqual(graph.parse_errors, ("pkg/bad.py",))
        self.assertEqual(graph.edges["pkg.bad"], ())
        self.assertEqual(graph.edges["pkg.ok"], ("pkg.bad",))

    def test_null_bytes_are_a_parse_error(self) -> None:
        graph = build_module_graph_from_sources({"m.py": b"x = 1\x00\n"})
        self.assertEqual(graph.parse_errors, ("m.py",))

    def test_duplicate_module_name_prefers_first_path(self) -> None:
        graph = build_module_graph_from_sources({"pkg/__init__.py": "", "pkg.py": ""})
        self.assertEqual(graph.modules, {"pkg": "pkg.py"})

    def test_build_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in DIAMOND.items():
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text)
            (root / "app" / "__pycache__").mkdir()
            (root / "app" / "__pycache__" / "junk.py").write_text("import app.top\n")
            (root / ".hidden").mkdir()
            (root / ".hidden" / "x.py").write_text("")
            (root / "app" / "broken.py").write_text("import (\n")
            graph = build_module_graph(root)
        self.assertEqual(sorted(graph.modules), ["app", "app.base", "app.broken", "app.left", "app.right", "app.top"])
        self.assertEqual(graph.parse_errors, ("app/broken.py",))
        self.assertEqual(graph.edges["app.top"], ("app.left", "app.right"))

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_module_graph("/nonexistent/definitely/not/here")


class TestCycles(unittest.TestCase):
    def test_no_cycles_in_diamond(self) -> None:
        graph = build_module_graph_from_sources(DIAMOND)
        self.assertEqual(find_cycles(graph.edges), [])

    def test_canonical_sorted_cycles(self) -> None:
        edges = {"z": ["y"], "y": ["x"], "x": ["z"], "b": ["a"], "a": ["b", "x"], "solo": ["solo"], "free": []}
        self.assertEqual(find_cycles(edges), [["a", "b"], ["solo"], ["x", "y", "z"]])

    def test_cycles_independent_of_insertion_order(self) -> None:
        one = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["a"]}
        two = {"d": ["a"], "c": ["a"], "b": ["c"], "a": ["b"]}
        self.assertEqual(find_cycles(one), find_cycles(two))
        self.assertEqual(strongly_connected_components(one), [["a", "b", "c"], ["d"]])

    def test_cycle_from_source_imports(self) -> None:
        graph = build_module_graph_from_sources(
            {"p/__init__.py": "", "p/a.py": "from . import b\n", "p/b.py": "from p import a\n"}
        )
        self.assertEqual(find_cycles(graph.edges), [["p.a", "p.b"]])

    def test_deep_chain_does_not_recurse(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        edges["m05000"] = ["m00000"]
        self.assertEqual(len(find_cycles(edges)[0]), 5001)


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        graph = build_module_graph_from_sources(DIAMOND)
        self.assertEqual(plan_waves(graph.edges), [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])

    def test_waves_are_sorted_and_cover_targets(self) -> None:
        self.assertEqual(plan_waves({"c": ["z"], "b": ["z"], "a": []}), [["a", "z"], ["b", "c"]])

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"top": ["a"], "a": ["b"], "b": ["a", "leaf"], "leaf": []}
        self.assertEqual(plan_waves(edges), [["leaf"], ["a", "b"], ["top"]])

    def test_every_module_appears_once(self) -> None:
        edges = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": ["e"], "e": ["d"], "f": []}
        waves = plan_waves(edges)
        flat = [m for wave in waves for m in wave]
        self.assertEqual(sorted(flat), ["a", "b", "c", "d", "e", "f"])
        self.assertEqual(len(flat), len(set(flat)))
        for wave in waves:
            self.assertEqual(wave, sorted(wave))

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_module_graph_from_sources(DIAMOND)

    def test_transitive_impact_of_base(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph.edges, ["app.base"]), ["app.base", "app.left", "app.right", "app.top"]
        )

    def test_minimal_impact_of_branch(self) -> None:
        self.assertEqual(impacted_modules(self.graph.edges, ["app.left"]), ["app.left", "app.top"])
        self.assertEqual(impacted_modules(self.graph.edges, ["app.top"]), ["app.top"])
        self.assertEqual(impacted_modules(self.graph.edges, ["unknown"]), [])

    def test_impact_through_cycle(self) -> None:
        edges = {"a": ["b"], "b": ["a"], "c": ["a"], "d": []}
        self.assertEqual(impacted_modules(edges, ["b"]), ["a", "b", "c"])

    def test_impact_from_paths(self) -> None:
        self.assertEqual(
            impacted_modules_for_paths(self.graph, ["./app/right.py", "docs/readme.md"]), ["app.right", "app.top"]
        )
        self.assertEqual(
            changed_paths_to_modules(self.graph, ["app\\left.py", "nope.py"]), (["app.left"], ["nope.py"])
        )

    def test_impacted_waves_preserve_order(self) -> None:
        impacted = impacted_modules(self.graph.edges, ["app.base"])
        self.assertEqual(
            impacted_waves(self.graph.edges, impacted), [["app.base"], ["app.left", "app.right"], ["app.top"]]
        )


class TestSummary(unittest.TestCase):
    def test_summary_fields(self) -> None:
        graph = build_module_graph_from_sources(DIAMOND)
        summary = build_summary(graph, ["app/left.py"])
        self.assertEqual(summary["node_count"], 5)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])
        self.assertEqual(summary["changed_modules"], ["app.left"])
        self.assertEqual(summary["impacted_modules"], ["app.left", "app.top"])
        self.assertEqual(summary["impacted_waves"], [["app.left"], ["app.top"]])
        self.assertEqual(summary["unmatched_paths"], [])
        self.assertEqual(summary["parse_errors"], [])

    def test_summary_without_changes(self) -> None:
        summary = build_summary(ModuleGraph())
        self.assertEqual(summary["node_count"], 0)
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["waves"], [])

    def test_json_is_deterministic_and_round_trips(self) -> None:
        graph = build_module_graph_from_sources(
            {"p/__init__.py": "", "p/a.py": "from . import b\n", "p/b.py": "from . import a\n", "p/bad.py": "(\n"}
        )
        summary = build_summary(graph, ["p/a.py"])
        text = summary_to_json(summary)
        self.assertEqual(text, summary_to_json(build_summary(graph, ["p/a.py"])))
        self.assertTrue(text.endswith("\n"))
        loaded = json.loads(text)
        self.assertEqual(loaded["cycles"], [["p.a", "p.b"]])
        self.assertEqual(loaded["impacted_modules"], ["p.a", "p.b"])
        self.assertEqual(loaded["parse_errors"], ["p/bad.py"])
        self.assertEqual(list(loaded), sorted(loaded))


if __name__ == "__main__":
    unittest.main()
