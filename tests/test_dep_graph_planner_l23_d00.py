import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_d00 import (
    build_dependency_graph,
    build_graph_from_sources,
    module_name_for_path,
    resolve_relative,
)
from repo_ready.dep_graph_planner_l23_d00 import (
    find_cycles,
    impacted_modules,
    impacted_waves,
    plan_waves,
    strongly_connected_components,
    summarize,
    summary_to_json,
)


class TestModuleNames(unittest.TestCase):
    def test_paths_map_to_modules(self) -> None:
        self.assertEqual(module_name_for_path("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for_path("./top.py"), "top")
        self.assertIsNone(module_name_for_path("pkg/readme.txt"))
        self.assertIsNone(module_name_for_path("bad-name/mod.py"))

    def test_resolve_relative(self) -> None:
        self.assertEqual(resolve_relative("pkg.a", False, 1, "b"), "pkg.b")
        self.assertEqual(resolve_relative("pkg", True, 1, "b"), "pkg.b")
        self.assertEqual(resolve_relative("pkg.sub.a", False, 2, None), "pkg")
        self.assertIsNone(resolve_relative("top", False, 2, "x"))


class TestExtraction(unittest.TestCase):
    def test_relative_and_package_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from . import util\n",
                "pkg/util.py": "import os\n",
                "pkg/core.py": "from .util import helper\nfrom pkg import models\n",
                "pkg/models.py": "def f():\n    from .sub import deep\n",
                "pkg/sub/__init__.py": "",
                "pkg/sub/deep.py": "from .. import util\nfrom ..missing import x\nimport pkg.sub\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ["pkg.util"])
        self.assertEqual(graph.edges["pkg.core"], ["pkg.models", "pkg.util"])
        self.assertEqual(graph.edges["pkg.models"], ["pkg.sub.deep"])
        self.assertEqual(graph.edges["pkg.sub.deep"], ["pkg", "pkg.sub", "pkg.util"])
        self.assertEqual(graph.edges["pkg.util"], [])
        self.assertEqual(graph.parse_errors, [])

    def test_external_and_self_imports_ignored(self) -> None:
        graph = build_graph_from_sources({"a.py": "import json\nimport a\nfrom collections import deque\n"})
        self.assertEqual(graph.edges, {"a": []})
        self.assertEqual(graph.edge_count, 0)

    def test_syntax_error_is_reported_and_kept_as_node(self) -> None:
        graph = build_graph_from_sources({"good.py": "import bad\n", "bad.py": "def (:\n"})
        self.assertEqual(graph.parse_errors, ["bad.py"])
        self.assertEqual(graph.edges, {"bad": [], "good": ["bad"]})
        self.assertEqual(summarize(graph)["parse_errors"], ["bad.py"])

    def test_build_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "src" / "app"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("")
            (pkg / "main.py").write_text("from .lib import run\n")
            (pkg / "lib.py").write_text("import app\n")
            (pkg / "broken.py").write_text("x = (\n")
            (root / "src" / ".hidden").mkdir()
            (root / "src" / ".hidden" / "x.py").write_text("import app\n")
            (pkg / "__pycache__").mkdir()
            (pkg / "__pycache__" / "junk.py").write_text("")
            (pkg / "bad.py").write_bytes(b"\xff\xfe\x00")
            graph = build_dependency_graph(root)
        self.assertEqual(
            graph.modules,
            {
                "app": "src/app/__init__.py",
                "app.bad": "src/app/bad.py",
                "app.broken": "src/app/broken.py",
                "app.lib": "src/app/lib.py",
                "app.main": "src/app/main.py",
            },
        )
        self.assertEqual(graph.edges["app.main"], ["app.lib"])
        self.assertEqual(graph.edges["app.lib"], ["app"])
        self.assertEqual(graph.parse_errors, ["src/app/bad.py", "src/app/broken.py"])
        self.assertEqual(graph.module_for_path("src/app/lib.py"), "app.lib")

    def test_missing_root_is_empty(self) -> None:
        graph = build_dependency_graph(os.path.join(tempfile.gettempdir(), "does-not-exist-l23"))
        self.assertEqual((graph.node_count, graph.edge_count), (0, 0))


DIAMOND = {"top": ["left", "right"], "left": ["base"], "right": ["base"], "base": []}


class TestPlanner(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        self.assertEqual(plan_waves(DIAMOND), [["base"], ["left", "right"], ["top"]])
        self.assertEqual(find_cycles(DIAMOND), [])

    def test_waves_are_order_independent(self) -> None:
        reordered = {key: list(reversed(DIAMOND[key])) for key in reversed(list(DIAMOND))}
        self.assertEqual(plan_waves(reordered), plan_waves(DIAMOND))

    def test_implicit_target_nodes(self) -> None:
        self.assertEqual(plan_waves({"a": ["b"]}), [["b"], ["a"]])

    def test_cycles_are_canonical(self) -> None:
        edges = {"c": ["a"], "a": ["b"], "b": ["c", "d"], "d": [], "e": ["e"], "f": ["d"]}
        self.assertEqual(find_cycles(edges), [["a", "b", "c"], ["e"]])
        self.assertIn(["d"], strongly_connected_components(edges))

    def test_cycles_share_a_wave(self) -> None:
        edges = {"app": ["x"], "x": ["y"], "y": ["x", "base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["x", "y"], ["app"]])

    def test_every_node_planned_once(self) -> None:
        edges = {f"m{i}": [f"m{(i + 1) % 5}", f"n{i}"] for i in range(5)}
        waves = plan_waves(edges)
        flat = [node for wave in waves for node in wave]
        self.assertEqual(sorted(flat), sorted(set(flat)))
        self.assertEqual(len(flat), 10)
        for wave in waves:
            self.assertEqual(wave, sorted(wave))

    def test_deep_chain_has_no_recursion_limit(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(3000)}
        self.assertEqual(len(plan_waves(edges)), 3001)
        self.assertEqual(find_cycles(edges), [])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/base.py": "",
                "pkg/left.py": "from . import base\n",
                "pkg/right.py": "from .base import thing\n",
                "pkg/top.py": "from . import left, right\n",
                "pkg/other.py": "",
            }
        )

    def test_transitive_impact(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["pkg/base.py"]),
            ["pkg.base", "pkg.left", "pkg.right", "pkg.top"],
        )
        self.assertEqual(impacted_modules(self.graph, ["pkg/left.py"]), ["pkg.left", "pkg.top"])
        self.assertEqual(impacted_modules(self.graph, ["pkg/top.py", "pkg/other.py"]), ["pkg.other", "pkg.top"])

    def test_unknown_paths_ignored(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["README.md", "nope/x.py"]), [])

    def test_impacted_waves(self) -> None:
        self.assertEqual(
            impacted_waves(self.graph, ["pkg/base.py"]),
            [["pkg.base"], ["pkg.left", "pkg.right"], ["pkg.top"]],
        )

    def test_impact_through_cycle(self) -> None:
        edges = {"a": ["b"], "b": ["a"], "c": ["a"], "d": []}
        self.assertEqual(impacted_modules(edges, ["b.py"]), ["a", "b", "c"])


class TestSummary(unittest.TestCase):
    def test_summary_and_json(self) -> None:
        summary = summarize(DIAMOND, ["left.py"])
        self.assertEqual(summary["node_count"], 4)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["base"], ["left", "right"], ["top"]])
        self.assertEqual(summary["impacted_modules"], ["left", "top"])
        text = summary_to_json(summary)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(summarize(dict(reversed(DIAMOND.items())), ["left.py"])))

    def test_summary_without_changes(self) -> None:
        self.assertEqual(summarize({})["impacted_modules"], [])
        self.assertEqual(summarize({}), {
            "node_count": 0,
            "edge_count": 0,
            "cycles": [],
            "waves": [],
            "impacted_modules": [],
            "impacted_waves": [],
        })


if __name__ == "__main__":
    unittest.main()
