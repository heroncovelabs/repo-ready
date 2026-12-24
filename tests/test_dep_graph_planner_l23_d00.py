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
    plan_impacted_waves,
    plan_waves,
    summarize,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/top.py": "from app import left, right\n",
    "app/left.py": "from . import base\n",
    "app/right.py": "import app.base\n",
    "app/base.py": "import os\nimport json\n",
}


class TestModuleNames(unittest.TestCase):
    def test_paths_map_to_dotted_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), "pkg.mod")
        self.assertEqual(module_name_for_path("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("./pkg\\sub\\mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for_path("top.py"), "top")

    def test_non_modules_are_rejected(self) -> None:
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("__init__.py"))
        self.assertIsNone(module_name_for_path("my-dir/mod.py"))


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
        self.assertEqual(graph.modules["app.top"], "app/top.py")
        self.assertEqual(graph.errors, {})

    def test_relative_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from .core import run\n",
                "pkg/core.py": "",
                "pkg/sub/__init__.py": "from . import helpers\n",
                "pkg/sub/helpers.py": "from .. import core\nfrom ..core import run\n",
                "pkg/sub/deep.py": "from ...outside import x\nfrom .helpers import *\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.sub.helpers",))
        self.assertEqual(graph.edges["pkg.sub.helpers"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.sub.deep"], ("pkg.sub.helpers",))

    def test_from_package_import_name_falls_back_to_package(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "VALUE = 1\n",
                "pkg/user.py": "from . import VALUE\nfrom pkg import VALUE as v\n",
            }
        )
        self.assertEqual(graph.edges["pkg.user"], ("pkg",))

    def test_dotted_import_uses_longest_known_prefix(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": "import pkg.a.missing\nimport pkg.b.attr\n",
                "pkg/b.py": "",
            }
        )
        self.assertEqual(graph.edges["pkg.a"], ("pkg.b",))

    def test_external_and_self_imports_are_dropped(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from . import helper\nimport requests\n",
                "solo.py": "from . import sibling\nimport solo\n",
            }
        )
        self.assertEqual(graph.edges, {"pkg": (), "solo": ()})

    def test_nested_and_conditional_imports_are_found(self) -> None:
        graph = build_graph_from_sources(
            {
                "a.py": "def f():\n    import b\n",
                "b.py": "try:\n    import c\nexcept ImportError:\n    pass\n",
                "c.py": "",
            }
        )
        self.assertEqual(graph.edges, {"a": ("b",), "b": ("c",), "c": ()})

    def test_syntax_errors_are_reported_and_kept_as_nodes(self) -> None:
        graph = build_graph_from_sources(
            {
                "a.py": "import b\n",
                "b.py": "def broken(:\n    import a\n",
                "c.py": "import a\n",
            }
        )
        self.assertEqual(graph.edges, {"a": ("b",), "b": (), "c": ("a",)})
        self.assertEqual(sorted(graph.errors), ["b.py"])
        self.assertIn("SyntaxError", graph.errors["b.py"])
        self.assertIn("line 1", graph.errors["b.py"])

    def test_null_bytes_are_reported(self) -> None:
        graph = build_graph_from_sources({"a.py": b"import b\x00\n"})
        self.assertEqual(graph.edges, {"a": ()})
        self.assertIn("a.py", graph.errors)

    def test_build_graph_scans_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, source in DIAMOND.items():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(source, encoding="utf-8")
            (root / ".venv" / "lib").mkdir(parents=True)
            (root / ".venv" / "lib" / "ignored.py").write_text("import app\n", encoding="utf-8")
            (root / "app" / "notes.txt").write_text("import app\n", encoding="utf-8")
            graph = build_graph(root)
        self.assertEqual(graph, build_graph_from_sources(DIAMOND))


class TestCycles(unittest.TestCase):
    def test_acyclic_graph_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles(build_graph_from_sources(DIAMOND).edges), [])

    def test_cycles_are_canonical_and_sorted(self) -> None:
        edges = {"z": ["y"], "y": ["x"], "x": ["z"], "b": ["a"], "a": ["b", "c"], "c": [], "s": ["s"]}
        self.assertEqual(find_cycles(edges), [["a", "b"], ["s"], ["x", "y", "z"]])

    def test_cycles_do_not_depend_on_input_order(self) -> None:
        forward = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["a"]}
        backward = {key: list(reversed(value)) for key, value in reversed(list(forward.items()))}
        self.assertEqual(find_cycles(forward), find_cycles(backward))
        self.assertEqual(plan_waves(forward), plan_waves(backward))

    def test_import_cycle_from_sources(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": "from .b import x\n",
                "pkg/b.py": "from . import a\n",
            }
        )
        self.assertEqual(find_cycles(graph.edges), [["pkg.a", "pkg.b"]])

    def test_deep_chain_does_not_hit_recursion_limit(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        edges["m05000"] = ["m00000"]
        cycles = find_cycles(edges)
        self.assertEqual(len(cycles), 1)
        self.assertEqual(len(cycles[0]), 5001)


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(plan_waves(graph.edges), [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])

    def test_dependency_only_nodes_are_included(self) -> None:
        self.assertEqual(plan_waves({"b": ["a"], "c": ("a", "b")}), [["a"], ["b"], ["c"]])

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"app": ["x"], "x": ["y"], "y": ["x", "base"], "base": [], "other": []}
        self.assertEqual(plan_waves(edges), [["base", "other"], ["x", "y"], ["app"]])

    def test_every_module_appears_once(self) -> None:
        edges = {"a": ["b", "c"], "b": ["c"], "c": ["a"], "d": ["a"], "e": []}
        waves = plan_waves(edges)
        flat = [module for wave in waves for module in wave]
        self.assertEqual(sorted(flat), ["a", "b", "c", "d", "e"])
        self.assertEqual(len(flat), len(set(flat)))
        for wave in waves:
            self.assertEqual(wave, sorted(wave))

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources(
            {
                **DIAMOND,
                "app/cli.py": "from .top import main\n",
                "app/unrelated.py": "import app.left\n",
            }
        )

    def test_transitive_dependents_of_base(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["app/base.py"]),
            ["app.base", "app.cli", "app.left", "app.right", "app.top", "app.unrelated"],
        )

    def test_impact_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["app/right.py"]), ["app.cli", "app.right", "app.top"])
        self.assertEqual(impacted_modules(self.graph, ["app/cli.py"]), ["app.cli"])

    def test_paths_are_normalized_and_unknown_paths_ignored(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["./app\\right.py", "docs/index.md", "missing.py"]),
            ["app.cli", "app.right", "app.top"],
        )
        self.assertEqual(impacted_modules(self.graph, []), [])

    def test_impacted_waves_are_ordered_and_sorted(self) -> None:
        self.assertEqual(
            plan_impacted_waves(self.graph, ["app/left.py", "app/right.py"]),
            [["app.left", "app.right"], ["app.top", "app.unrelated"], ["app.cli"]],
        )

    def test_impact_through_cycle(self) -> None:
        graph = build_graph_from_sources({"a.py": "import b\n", "b.py": "import a\n", "c.py": "import a\n", "d.py": ""})
        self.assertEqual(impacted_modules(graph, ["b.py"]), ["a", "b", "c"])
        self.assertEqual(plan_impacted_waves(graph, ["b.py"]), [["a", "b"], ["c"]])


class TestSummary(unittest.TestCase):
    def test_summary_fields(self) -> None:
        graph = build_graph_from_sources({**DIAMOND, "app/bad.py": "def (\n"})
        summary = summarize(graph, ["app/left.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["app", "app.bad", "app.base"], ["app.left", "app.right"], ["app.top"]])
        self.assertEqual(summary["impacted_modules"], ["app.left", "app.top"])
        self.assertEqual(summary["impacted_waves"], [["app.left"], ["app.top"]])
        self.assertEqual(list(summary["errors"]), ["app/bad.py"])

    def test_summary_without_changes(self) -> None:
        summary = summarize(build_graph_from_sources({"a.py": "import b\n", "b.py": "import a\n"}))
        self.assertEqual(summary["cycles"], [["a", "b"]])
        self.assertEqual(summary["waves"], [["a", "b"]])
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])

    def test_json_round_trip_is_stable(self) -> None:
        summary = summarize(build_graph_from_sources(DIAMOND), ["app/base.py"])
        text = summary_to_json(summary)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(json.loads(text)))
        self.assertLess(text.index('"cycles"'), text.index('"edge_count"'))


if __name__ == "__main__":
    unittest.main()
