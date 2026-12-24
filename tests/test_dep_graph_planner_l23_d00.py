import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_d00 import (
    build_graph,
    build_graph_from_sources,
    extract_dependencies,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_d00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    plan_waves,
    strongly_connected_components,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/base.py": "import os\n",
    "app/left.py": "from app import base\n",
    "app/right.py": "import app.base\n",
    "app/top.py": "from app.left import thing\nfrom app.right import other\n",
}


class ModuleNameTestCase(unittest.TestCase):
    def test_maps_paths_to_modules(self) -> None:
        self.assertEqual(module_name_for_path("pkg/__init__.py"), ("pkg", True))
        self.assertEqual(module_name_for_path("pkg/sub/mod.py"), ("pkg.sub.mod", False))
        self.assertEqual(module_name_for_path("pkg\\mod.py"), ("pkg.mod", False))

    def test_rejects_unusable_paths(self) -> None:
        self.assertIsNone(module_name_for_path("__init__.py"))
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("my-pkg/mod.py"))


class ExtractionTestCase(unittest.TestCase):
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
        self.assertEqual(graph.syntax_errors, ())

    def test_relative_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from . import core\nfrom .sub import leaf\n",
                "pkg/core.py": "from .util import helper\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "",
                "pkg/sub/leaf.py": "from .. import util\nfrom ..core import name\nfrom . import *\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core", "pkg.sub.leaf"))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.leaf"], ("pkg.core", "pkg.sub", "pkg.util"))

    def test_relative_import_beyond_root_is_ignored(self) -> None:
        deps = extract_dependencies("from ... import x\n", "pkg.mod", is_package=False, known_modules={"pkg", "x"})
        self.assertEqual(deps, [])

    def test_external_and_self_imports_are_ignored(self) -> None:
        source = "import json\nimport pkg.mod\nfrom requests import get\n"
        deps = extract_dependencies(source, "pkg.mod", is_package=False, known_modules={"pkg", "pkg.mod"})
        self.assertEqual(deps, [])

    def test_nested_and_longest_prefix_imports(self) -> None:
        source = "def f():\n    import pkg.a.missing\n"
        deps = extract_dependencies(source, "main", is_package=False, known_modules={"pkg", "pkg.a", "main"})
        self.assertEqual(deps, ["pkg.a"])

    def test_syntax_errors_are_recorded(self) -> None:
        graph = build_graph_from_sources({"pkg/__init__.py": "", "pkg/bad.py": "def broken(:\n", "pkg/nul.py": "x = 1\0"})
        self.assertEqual(graph.syntax_errors, ("pkg/bad.py", "pkg/nul.py"))
        self.assertEqual(graph.edges["pkg.bad"], ())
        with self.assertRaises(SyntaxError):
            extract_dependencies("def broken(:\n", "m", is_package=False, known_modules=set())

    def test_duplicate_module_prefers_first_path(self) -> None:
        graph = build_graph_from_sources({"pkg.py": "", "pkg/__init__.py": ""})
        self.assertEqual(graph.modules, {"pkg": "pkg.py"})


class BuildGraphFromDiskTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str = "") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")

    def test_walks_tree_and_skips_hidden_dirs(self) -> None:
        self.write("pkg/__init__.py")
        self.write("pkg/a.py", "from . import b\n")
        self.write("pkg/b.py")
        self.write("pkg/__pycache__/c.py")
        self.write(".venv/d.py")
        graph = build_graph(self.root)
        self.assertEqual(sorted(graph.modules), ["pkg", "pkg.a", "pkg.b"])
        self.assertEqual(graph.edges["pkg.a"], ("pkg.b",))

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_graph(self.root / "missing")


class PlannerTestCase(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        graph = {"top": ["left", "right"], "left": ["base"], "right": ["base"], "base": []}
        self.assertEqual(plan_waves(graph), [["base"], ["left", "right"], ["top"]])
        self.assertEqual(find_cycles(graph), [])

    def test_waves_include_targets_missing_as_keys(self) -> None:
        self.assertEqual(plan_waves({"b": ["a"], "c": ["a"]}), [["a"], ["b", "c"]])

    def test_cycles_are_canonical(self) -> None:
        graph = {"z": ["y"], "y": ["x"], "x": ["z"], "b": ["a"], "a": ["b", "x"], "s": ["s"], "solo": []}
        self.assertEqual(find_cycles(graph), [["a", "b"], ["s"], ["x", "y", "z"]])
        self.assertEqual(strongly_connected_components(graph), [["a", "b"], ["s"], ["solo"], ["x", "y", "z"]])

    def test_cycles_share_a_wave(self) -> None:
        graph = {"app": ["a"], "a": ["b"], "b": ["a", "base"], "base": []}
        self.assertEqual(plan_waves(graph), [["base"], ["a", "b"], ["app"]])

    def test_results_do_not_depend_on_insertion_order(self) -> None:
        forward = {"c": ["b"], "b": ["a"], "a": ["c"], "d": ["a"]}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(find_cycles(forward), find_cycles(backward))
        self.assertEqual(plan_waves(forward), plan_waves(backward))

    def test_deep_chain_does_not_recurse(self) -> None:
        graph = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        self.assertEqual(len(plan_waves(graph)), 5001)
        self.assertEqual(find_cycles(graph), [])


class ImpactTestCase(unittest.TestCase):
    def setUp(self) -> None:
        sources = dict(DIAMOND)
        sources["app/cli.py"] = "from app import top\n"
        sources["app/unrelated.py"] = "import app.right\n"
        self.graph = build_graph_from_sources(sources)

    def test_transitive_impact(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["app/base.py"]),
            ["app.base", "app.cli", "app.left", "app.right", "app.top", "app.unrelated"],
        )
        self.assertEqual(impacted_modules(self.graph, ["./app/left.py"]), ["app.cli", "app.left", "app.top"])

    def test_unknown_and_leaf_paths(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["docs/readme.md"]), [])
        self.assertEqual(impacted_modules(self.graph, ["app\\cli.py"]), ["app.cli"])

    def test_impact_through_cycle(self) -> None:
        graph = build_graph_from_sources({"a.py": "import b\n", "b.py": "import a\n", "c.py": "import b\n", "d.py": ""})
        self.assertEqual(impacted_modules(graph, ["a.py"]), ["a", "b", "c"])


class SummaryTestCase(unittest.TestCase):
    def test_summary_and_json(self) -> None:
        sources = dict(DIAMOND)
        sources["app/bad.py"] = "import (\n"
        graph = build_graph_from_sources(sources)
        summary = build_summary(graph, ["app/left.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["app", "app.bad", "app.base"], ["app.left", "app.right"], ["app.top"]])
        self.assertEqual(summary["impacted_modules"], ["app.left", "app.top"])
        self.assertEqual(summary["impacted_waves"], [["app.left"], ["app.top"]])
        self.assertEqual(summary["syntax_errors"], ["app/bad.py"])

        encoded = summary_to_json(summary)
        self.assertEqual(json.loads(encoded), summary)
        self.assertEqual(encoded, summary_to_json(build_summary(graph, ["app/left.py"])))

    def test_summary_reports_cycles(self) -> None:
        graph = build_graph_from_sources({"a.py": "import b\n", "b.py": "from a import x\n"})
        summary = build_summary(graph)
        self.assertEqual(summary["cycles"], [["a", "b"]])
        self.assertEqual(summary["waves"], [["a", "b"]])
        self.assertEqual(summary["impacted_modules"], [])


if __name__ == "__main__":
    unittest.main()
