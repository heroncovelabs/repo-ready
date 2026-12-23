import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_d00 import (
    build_graph_from_directory,
    build_graph_from_sources,
    extract_import_targets,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_d00 import (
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


class TestModuleNames(unittest.TestCase):
    def test_paths_map_to_dotted_modules(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), ("pkg.mod", False))
        self.assertEqual(module_name_for_path("pkg/__init__.py"), ("pkg", True))
        self.assertEqual(module_name_for_path("src/pkg/mod.py"), ("pkg.mod", False))
        self.assertEqual(module_name_for_path(".\\pkg\\sub\\x.py"), ("pkg.sub.x", False))

    def test_non_modules_are_rejected(self) -> None:
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("__init__.py"))
        self.assertIsNone(module_name_for_path("my-scripts/run.py"))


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
                "pkg/__init__.py": "from . import core\n",
                "pkg/core.py": "from .util import helper\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "",
                "pkg/sub/leaf.py": "from .. import util\nfrom ..core import run\nfrom . import *\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.leaf"], ("pkg.core", "pkg.sub", "pkg.util"))

    def test_relative_import_above_top_level_is_ignored(self) -> None:
        targets = extract_import_targets("from ... import x\n", "pkg.mod", False)
        self.assertEqual(targets, [])

    def test_name_import_from_package_resolves_to_package(self) -> None:
        graph = build_graph_from_sources(
            {"pkg/__init__.py": "VALUE = 1\n", "pkg/a.py": "from pkg import VALUE\n"}
        )
        self.assertEqual(graph.edges["pkg.a"], ("pkg",))

    def test_external_and_self_imports_are_dropped(self) -> None:
        graph = build_graph_from_sources(
            {"pkg/__init__.py": "from . import name\nimport json\nimport requests.adapters\n"}
        )
        self.assertEqual(graph.edges, {"pkg": ()})

    def test_src_layout_and_function_level_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "src/lib/__init__.py": "",
                "src/lib/a.py": "def f():\n    import lib.b\n",
                "src/lib/b.py": "",
            }
        )
        self.assertEqual(graph.edges["lib.a"], ("lib.b",))
        self.assertEqual(graph.modules["lib.a"], "src/lib/a.py")

    def test_syntax_error_is_reported_without_edges(self) -> None:
        graph = build_graph_from_sources(
            {"pkg/__init__.py": "", "pkg/bad.py": "import pkg\ndef broken(:\n"}
        )
        self.assertEqual(graph.edges["pkg.bad"], ())
        self.assertEqual(list(graph.errors), ["pkg/bad.py"])
        self.assertTrue(graph.errors["pkg/bad.py"].startswith("SyntaxError: line 2:"))

    def test_extract_raises_syntax_error(self) -> None:
        with self.assertRaises(SyntaxError):
            extract_import_targets("def (\n", "m", False)

    def test_build_from_directory_skips_hidden_and_cache_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative, source in {
                **DIAMOND,
                ".venv/app/base.py": "",
                "app/__pycache__/junk.py": "",
            }.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source, encoding="utf-8")
            graph = build_graph_from_directory(root)
        self.assertEqual(graph, build_graph_from_sources(DIAMOND))


class TestCycles(unittest.TestCase):
    def test_no_cycles_in_diamond(self) -> None:
        self.assertEqual(find_cycles(build_graph_from_sources(DIAMOND).edges), [])

    def test_canonical_sorted_components(self) -> None:
        adjacency = {"z": ["y"], "y": ["x"], "x": ["z"], "b": ["a"], "a": ["b"], "s": ["s"], "q": ["x"]}
        self.assertEqual(find_cycles(adjacency), [["a", "b"], ["s"], ["x", "y", "z"]])
        reordered = dict(reversed(list(adjacency.items())))
        self.assertEqual(find_cycles(reordered), find_cycles(adjacency))

    def test_cycle_from_relative_imports(self) -> None:
        graph = build_graph_from_sources(
            {"p/__init__.py": "", "p/a.py": "from . import b\n", "p/b.py": "from .a import x\n"}
        )
        self.assertEqual(find_cycles(graph.edges), [["p.a", "p.b"]])

    def test_deep_chain_does_not_recurse(self) -> None:
        adjacency = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        adjacency["m05000"] = ["m00000"]
        self.assertEqual(len(find_cycles(adjacency)[0]), 5001)


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            plan_waves(graph.edges),
            [["app", "app.base"], ["app.left", "app.right"], ["app.top"]],
        )

    def test_waves_sorted_and_order_independent(self) -> None:
        adjacency = {"d": ["b", "c"], "c": ["a"], "b": ["a"], "e": []}
        waves = plan_waves(adjacency)
        self.assertEqual(waves, [["a", "e"], ["b", "c"], ["d"]])
        self.assertEqual(plan_waves(dict(reversed(list(adjacency.items())))), waves)

    def test_cycle_members_share_a_wave(self) -> None:
        adjacency = {"top": ["x"], "x": ["y"], "y": ["x", "base"], "base": []}
        self.assertEqual(plan_waves(adjacency), [["base"], ["x", "y"], ["top"]])

    def test_every_module_after_its_dependencies(self) -> None:
        adjacency = {"a": ["b", "c"], "b": ["d"], "c": ["d", "e"], "d": [], "e": ["d"]}
        position = {m: i for i, wave in enumerate(plan_waves(adjacency)) for m in wave}
        for module, dependencies in adjacency.items():
            for dependency in dependencies:
                self.assertLess(position[dependency], position[module])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources(
            {
                **DIAMOND,
                "app/unrelated.py": "",
                "app/cli.py": "from .top import main\n",
            }
        )

    def test_transitive_dependents(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["app/base.py"]),
            ["app.base", "app.cli", "app.left", "app.right", "app.top"],
        )

    def test_leaf_change_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["app/left.py"]), ["app.cli", "app.left", "app.top"])
        self.assertEqual(impacted_modules(self.graph, ["./app/cli.py"]), ["app.cli"])

    def test_unknown_paths_are_ignored(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["docs/index.md", "missing.py"]), [])

    def test_impact_through_cycle(self) -> None:
        graph = build_graph_from_sources(
            {"a.py": "import b\n", "b.py": "import a\n", "c.py": "import b\n", "d.py": ""}
        )
        self.assertEqual(impacted_modules(graph, ["a.py"]), ["a", "b", "c"])


class TestSummary(unittest.TestCase):
    def test_summary_fields(self) -> None:
        graph = build_graph_from_sources({**DIAMOND, "app/bad.py": "def (\n"})
        summary = summarize(graph, ["app/left.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(
            summary["waves"],
            [["app", "app.bad", "app.base"], ["app.left", "app.right"], ["app.top"]],
        )
        self.assertEqual(summary["impacted_modules"], ["app.left", "app.top"])
        self.assertEqual(summary["impacted_waves"], [["app.left"], ["app.top"]])
        self.assertEqual(list(summary["errors"]), ["app/bad.py"])

    def test_summary_without_changes(self) -> None:
        summary = summarize(build_graph_from_sources(DIAMOND))
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])

    def test_json_round_trip_is_stable(self) -> None:
        graph = build_graph_from_sources({"a.py": "import b\n", "b.py": "import a\n"})
        summary = summarize(graph, ["b.py"])
        text = summary_to_json(summary)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(json.loads(text)["cycles"], [["a", "b"]])
        self.assertEqual(text, summary_to_json(dict(reversed(list(summary.items())))))


if __name__ == "__main__":
    unittest.main()
