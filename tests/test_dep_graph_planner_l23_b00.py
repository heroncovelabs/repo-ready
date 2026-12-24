import itertools
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_b00 import (
    build_module_graph,
    extract_imports,
    module_name_for_path,
    scan_repository,
)
from repo_ready.dep_graph_planner_l23_b00 import (
    find_cycles,
    impacted_modules,
    modules_for_paths,
    plan_waves,
    summarize,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/top.py": "from app import left, right\n",
    "app/left.py": "from . import base\n",
    "app/right.py": "import app.base\n",
    "app/base.py": "import os\n",
}


class TestModuleNames(unittest.TestCase):
    def test_module_and_package_paths(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), ("pkg.mod", False))
        self.assertEqual(module_name_for_path("pkg/sub/__init__.py"), ("pkg.sub", True))
        self.assertEqual(module_name_for_path("./tool.py"), ("tool", False))
        self.assertEqual(module_name_for_path("pkg\\mod.py"), ("pkg.mod", False))

    def test_invalid_paths(self) -> None:
        for path in ("pkg/readme.md", "__init__.py", "/abs/mod.py"):
            with self.assertRaises(ValueError):
                module_name_for_path(path)


class TestExtractImports(unittest.TestCase):
    def test_absolute_imports(self) -> None:
        source = "import os, pkg.a as alias\nfrom pkg import b\n"
        self.assertEqual(extract_imports(source, "pkg.c"), {"os", "pkg.a", "pkg.b"})

    def test_relative_imports_from_module(self) -> None:
        source = "from . import x\nfrom .y import z\nfrom .. import top\n"
        self.assertEqual(extract_imports(source, "pkg.sub.mod"), {"pkg.sub.x", "pkg.sub.y.z", "pkg.top"})

    def test_relative_imports_from_package_init(self) -> None:
        self.assertEqual(extract_imports("from .core import run\n", "pkg", is_package=True), {"pkg.core.run"})

    def test_relative_import_above_top_level_is_ignored(self) -> None:
        self.assertEqual(extract_imports("from ... import x\n", "pkg.mod"), set())

    def test_star_import_and_nested_imports(self) -> None:
        source = "from .util import *\n\ndef f():\n    import pkg.lazy\n"
        self.assertEqual(extract_imports(source, "pkg.mod"), {"pkg.util", "pkg.lazy"})

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            extract_imports("def broken(:\n", "pkg.mod")


class TestBuildModuleGraph(unittest.TestCase):
    def test_diamond_edges(self) -> None:
        graph = build_module_graph(DIAMOND)
        self.assertEqual(
            graph.dependencies,
            {
                "app": [],
                "app.base": [],
                "app.left": ["app.base"],
                "app.right": ["app.base"],
                "app.top": ["app.left", "app.right"],
            },
        )
        self.assertEqual(graph.modules["app"], "app/__init__.py")
        self.assertEqual(graph.errors, {})

    def test_attribute_import_resolves_to_parent_module(self) -> None:
        graph = build_module_graph({"pkg/__init__.py": "", "pkg/core.py": "", "pkg/cli.py": "from pkg.core import run\n"})
        self.assertEqual(graph.dependencies["pkg.cli"], ["pkg.core"])

    def test_external_and_self_imports_are_dropped(self) -> None:
        graph = build_module_graph({"pkg/__init__.py": "from . import helper\nimport requests\n"})
        self.assertEqual(graph.dependencies, {"pkg": []})

    def test_syntax_error_is_reported_and_kept_as_node(self) -> None:
        graph = build_module_graph({"ok.py": "import bad\n", "bad.py": "def broken(:\n"})
        self.assertEqual(graph.dependencies, {"bad": [], "ok": ["bad"]})
        self.assertEqual(list(graph.errors), ["bad.py"])
        self.assertIn("line 1", graph.errors["bad.py"])

    def test_input_order_does_not_matter(self) -> None:
        expected = build_module_graph(DIAMOND)
        for order in itertools.permutations(DIAMOND):
            self.assertEqual(build_module_graph({path: DIAMOND[path] for path in order}), expected)

    def test_scan_repository(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, source in {**DIAMOND, ".venv/lib.py": "", "app/__pycache__/x.py": ""}.items():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(source, encoding="utf-8")
            self.assertEqual(scan_repository(root), build_module_graph(DIAMOND))


class TestCycles(unittest.TestCase):
    def test_no_cycles(self) -> None:
        self.assertEqual(find_cycles(build_module_graph(DIAMOND).dependencies), [])

    def test_canonical_sorted_components(self) -> None:
        deps = {"z": ["y"], "y": ["x"], "x": ["z"], "b": ["a"], "a": ["b"], "solo": ["solo"], "leaf": []}
        self.assertEqual(find_cycles(deps), [["a", "b"], ["solo"], ["x", "y", "z"]])

    def test_cycles_independent_of_order(self) -> None:
        items = [("m3", ["m1"]), ("m1", ["m2"]), ("m2", ["m3", "m4"]), ("m4", [])]
        for order in itertools.permutations(items):
            self.assertEqual(find_cycles(dict(order)), [["m1", "m2", "m3"]])

    def test_cycle_from_relative_imports(self) -> None:
        graph = build_module_graph({"p/__init__.py": "", "p/a.py": "from .b import f\n", "p/b.py": "from . import a\n"})
        self.assertEqual(find_cycles(graph.dependencies), [["p.a", "p.b"]])

    def test_deep_chain_does_not_recurse(self) -> None:
        deps = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        deps["m05000"] = ["m00000"]
        self.assertEqual(len(find_cycles(deps)[0]), 5001)


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        graph = build_module_graph(DIAMOND)
        self.assertEqual(plan_waves(graph.dependencies), [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])

    def test_waves_are_sorted_within_each_wave(self) -> None:
        deps = {"zeta": [], "alpha": [], "mid": ["zeta", "alpha"], "beta": ["zeta"]}
        self.assertEqual(plan_waves(deps), [["alpha", "zeta"], ["beta", "mid"]])

    def test_undeclared_dependency_becomes_node(self) -> None:
        self.assertEqual(plan_waves({"a": ["b"]}), [["b"], ["a"]])

    def test_cycle_members_share_a_wave(self) -> None:
        deps = {"base": [], "a": ["b", "base"], "b": ["a"], "top": ["a"], "self": ["self"]}
        self.assertEqual(plan_waves(deps), [["base", "self"], ["a", "b"], ["top"]])

    def test_restricted_waves(self) -> None:
        graph = build_module_graph(DIAMOND)
        self.assertEqual(plan_waves(graph.dependencies, only=["app.top", "app.left", "missing"]), [["app.left"], ["app.top"]])

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_module_graph({**DIAMOND, "app/extra.py": "", "tools/report.py": "from app.top import main\n"})

    def test_transitive_impact(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["app/base.py"]),
            ["app.base", "app.left", "app.right", "app.top", "tools.report"],
        )

    def test_leaf_change_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["tools/report.py"]), ["tools.report"])
        self.assertEqual(impacted_modules(self.graph, ["app/extra.py"]), ["app.extra"])

    def test_paths_are_normalized_and_unknown_paths_ignored(self) -> None:
        self.assertEqual(modules_for_paths(self.graph, ["./app/left.py", "app\\right.py", "README.md"]), ["app.left", "app.right"])
        self.assertEqual(impacted_modules(self.graph, ["docs/index.md"]), [])

    def test_impact_through_cycle(self) -> None:
        graph = build_module_graph({"a.py": "import b\n", "b.py": "import a\n", "c.py": "import a\n", "d.py": ""})
        self.assertEqual(impacted_modules(graph, ["b.py"]), ["a", "b", "c"])


class TestSummary(unittest.TestCase):
    def test_summary_fields(self) -> None:
        graph = build_module_graph({**DIAMOND, "app/broken.py": "import (\n"})
        summary = summarize(graph, ["app/left.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["app", "app.base", "app.broken"], ["app.left", "app.right"], ["app.top"]])
        self.assertEqual(summary["impacted_modules"], ["app.left", "app.top"])
        self.assertEqual(summary["impacted_waves"], [["app.left"], ["app.top"]])
        self.assertEqual(list(summary["errors"]), ["app/broken.py"])

    def test_json_round_trip_is_stable(self) -> None:
        summary = summarize(build_module_graph({"a.py": "import b\n", "b.py": "import a\n"}))
        text = summary_to_json(summary)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(json.loads(text)["cycles"], [["a", "b"]])
        self.assertEqual(text, summary_to_json(dict(reversed(list(summary.items())))))


if __name__ == "__main__":
    unittest.main()
