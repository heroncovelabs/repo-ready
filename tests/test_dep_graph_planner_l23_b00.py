import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_b00 import build_dependency_graph, module_name_for_path, scan_repository
from repo_ready.dep_graph_planner_l23_b00 import (
    find_cycles,
    impacted_modules,
    plan_waves,
    summarize,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/top.py": "from app import left, right\n",
    "app/left.py": "import app.base\n",
    "app/right.py": "from app.base import VALUE\n",
    "app/base.py": "import os\nVALUE = 1\n",
}


class TestModuleNames(unittest.TestCase):
    def test_paths_map_to_dotted_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for_path("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("./pkg\\mod.py"), "pkg.mod")
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("my-scripts/run.py"))


class TestExtraction(unittest.TestCase):
    def test_diamond_edges(self) -> None:
        graph = build_dependency_graph(DIAMOND)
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
        self.assertEqual(graph.parse_errors, {})

    def test_relative_imports(self) -> None:
        graph = build_dependency_graph(
            {
                "pkg/__init__.py": "from .core import run\n",
                "pkg/core.py": "from . import util\nfrom .sub import deep\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "from .. import util\n",
                "pkg/sub/deep.py": "from ..core import run\nfrom ...outside import x\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.sub.deep", "pkg.util"))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.deep"], ("pkg.core",))

    def test_relative_import_from_package_attribute_falls_back_to_package(self) -> None:
        graph = build_dependency_graph(
            {
                "pkg/__init__.py": "NAME = 1\n",
                "pkg/mod.py": "from . import NAME\n",
            }
        )
        self.assertEqual(graph.edges["pkg.mod"], ("pkg",))

    def test_external_and_self_imports_are_dropped(self) -> None:
        graph = build_dependency_graph(
            {
                "solo.py": "import json\nimport solo\nfrom collections import deque\n",
            }
        )
        self.assertEqual(graph.edges, {"solo": ()})

    def test_nested_and_conditional_imports_are_found(self) -> None:
        graph = build_dependency_graph(
            {
                "a.py": "def f():\n    import b\ntry:\n    from c import x\nexcept ImportError:\n    pass\n",
                "b.py": "",
                "c.py": "",
            }
        )
        self.assertEqual(graph.edges["a"], ("b", "c"))

    def test_syntax_error_keeps_node_and_records_error(self) -> None:
        graph = build_dependency_graph({"good.py": "import bad\n", "bad.py": "def broken(:\n"})
        self.assertEqual(graph.edges, {"bad": (), "good": ("bad",)})
        self.assertEqual(list(graph.parse_errors), ["bad.py"])
        self.assertTrue(graph.parse_errors["bad.py"].startswith("line 1:"))

    def test_scan_repository_reads_disk_and_skips_hidden_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relpath, source in DIAMOND.items():
                (root / relpath).parent.mkdir(parents=True, exist_ok=True)
                (root / relpath).write_text(source, encoding="utf-8")
            (root / ".venv").mkdir()
            (root / ".venv" / "hidden.py").write_text("import app\n", encoding="utf-8")
            graph = scan_repository(root)
        self.assertEqual(graph.edges, build_dependency_graph(DIAMOND).edges)


class TestCycles(unittest.TestCase):
    def test_no_cycles_in_diamond(self) -> None:
        self.assertEqual(find_cycles(build_dependency_graph(DIAMOND).edges), [])

    def test_canonical_sorted_components(self) -> None:
        edges = {
            "z": ["y"],
            "y": ["x"],
            "x": ["z"],
            "b": ["a"],
            "a": ["b", "c"],
            "c": [],
            "self": ["self"],
        }
        self.assertEqual(find_cycles(edges), [["a", "b"], ["self"], ["x", "y", "z"]])

    def test_cycles_independent_of_input_order(self) -> None:
        edges = {"a": ["b"], "b": ["c"], "c": ["a", "d"], "d": []}
        reordered = {key: list(reversed(edges[key])) for key in reversed(list(edges))}
        self.assertEqual(find_cycles(edges), find_cycles(reordered))
        self.assertEqual(find_cycles(edges), [["a", "b", "c"]])

    def test_cycles_from_source(self) -> None:
        graph = build_dependency_graph({"p/__init__.py": "", "p/a.py": "from . import b\n", "p/b.py": "from .a import f\n"})
        self.assertEqual(find_cycles(graph.edges), [["p.a", "p.b"]])

    def test_long_chain_does_not_recurse(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        edges["m05000"] = ["m00000"]
        cycles = find_cycles(edges)
        self.assertEqual(len(cycles), 1)
        self.assertEqual(len(cycles[0]), 5001)


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        self.assertEqual(
            plan_waves(build_dependency_graph(DIAMOND).edges),
            [["app", "app.base"], ["app.left", "app.right"], ["app.top"]],
        )

    def test_waves_sorted_within_and_stable(self) -> None:
        edges = {"c": [], "b": [], "a": ["c", "b"], "d": ["a"]}
        self.assertEqual(plan_waves(edges), [["b", "c"], ["a"], ["d"]])
        self.assertEqual(plan_waves(dict(reversed(list(edges.items())))), plan_waves(edges))

    def test_cycle_scheduled_as_single_unit(self) -> None:
        edges = {"base": [], "a": ["b", "base"], "b": ["a"], "top": ["a"]}
        self.assertEqual(plan_waves(edges), [["base"], ["a", "b"], ["top"]])

    def test_every_module_appears_once(self) -> None:
        edges = {"a": ["b"], "b": ["a"], "c": ["c"], "d": []}
        waves = plan_waves(edges)
        flat = [node for wave in waves for node in wave]
        self.assertEqual(sorted(flat), ["a", "b", "c", "d"])
        self.assertEqual(len(flat), len(set(flat)))

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])


class TestImpact(unittest.TestCase):
    def test_transitive_impact_of_base(self) -> None:
        graph = build_dependency_graph(DIAMOND)
        self.assertEqual(
            impacted_modules(graph, ["app/base.py"]),
            ["app.base", "app.left", "app.right", "app.top"],
        )

    def test_leaf_change_impacts_only_itself(self) -> None:
        graph = build_dependency_graph(DIAMOND)
        self.assertEqual(impacted_modules(graph, ["./app/top.py"]), ["app.top"])

    def test_unknown_and_non_python_paths_ignored(self) -> None:
        graph = build_dependency_graph(DIAMOND)
        self.assertEqual(impacted_modules(graph, ["README.md", "other/x.py"]), [])

    def test_impact_through_cycle(self) -> None:
        graph = build_dependency_graph(
            {"a.py": "import b\n", "b.py": "import a\n", "c.py": "import a\n", "d.py": ""}
        )
        self.assertEqual(impacted_modules(graph, ["b.py"]), ["a", "b", "c"])


class TestSummary(unittest.TestCase):
    def test_summary_fields(self) -> None:
        graph = build_dependency_graph({**DIAMOND, "app/broken.py": "import (\n"})
        summary = summarize(graph, ["app/left.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(
            summary["waves"],
            [["app", "app.base", "app.broken"], ["app.left", "app.right"], ["app.top"]],
        )
        self.assertEqual(summary["impacted_modules"], ["app.left", "app.top"])
        self.assertEqual(summary["impacted_waves"], [["app.left"], ["app.top"]])
        self.assertEqual(list(summary["parse_errors"]), ["app/broken.py"])

    def test_summary_without_changes(self) -> None:
        summary = summarize(build_dependency_graph(DIAMOND))
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])

    def test_json_round_trip_and_determinism(self) -> None:
        graph = build_dependency_graph(DIAMOND)
        text = summary_to_json(summarize(graph, ["app/base.py"]))
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summarize(graph, ["app/base.py"]))
        reordered = build_dependency_graph(dict(reversed(list(DIAMOND.items()))))
        self.assertEqual(summary_to_json(summarize(reordered, ["app/base.py"])), text)


if __name__ == "__main__":
    unittest.main()
