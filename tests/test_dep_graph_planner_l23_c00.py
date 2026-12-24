import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_c00 import (
    build_dependency_graph,
    build_graph_from_sources,
    extract_import_targets,
    module_name_for_path,
    resolve_relative,
)
from repo_ready.dep_graph_planner_l23_c00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    plan_waves,
    resolve_changed_paths,
    strongly_connected_components,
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
    def test_module_and_package_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), ("pkg.mod", False))
        self.assertEqual(module_name_for_path("pkg/sub/__init__.py"), ("pkg.sub", True))
        self.assertEqual(module_name_for_path("top.py"), ("top", False))

    def test_rejects_non_modules(self) -> None:
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("my-pkg/mod.py"))
        self.assertIsNone(module_name_for_path("__init__.py"))


class TestRelativeResolution(unittest.TestCase):
    def test_single_dot_from_module(self) -> None:
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 1, "other"), "pkg.sub.other")
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 1, None), "pkg.sub")

    def test_single_dot_from_package(self) -> None:
        self.assertEqual(resolve_relative("pkg.sub", True, 1, "mod"), "pkg.sub.mod")

    def test_double_dot(self) -> None:
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 2, "util"), "pkg.util")
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 2, None), "pkg")

    def test_beyond_top_level(self) -> None:
        self.assertIsNone(resolve_relative("pkg.mod", False, 3, "x"))
        self.assertIsNone(resolve_relative("top", False, 1, None))

    def test_extract_targets(self) -> None:
        targets = extract_import_targets("from .a import b, c\nimport x.y\n", "pkg.m", False)
        self.assertEqual(targets, ["pkg.a.b", "pkg.a.c", "x.y"])

    def test_relative_imports_in_graph(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from .core import run\n",
                "pkg/core.py": "from .util import helper\nfrom . import util\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "",
                "pkg/sub/leaf.py": "from ..core import run\nfrom .. import util\nfrom ... import nothing\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ["pkg.core"])
        self.assertEqual(graph.edges["pkg.core"], ["pkg.util"])
        self.assertEqual(graph.edges["pkg.sub.leaf"], ["pkg.core", "pkg.util"])
        self.assertEqual(graph.edges["pkg.sub"], [])

    def test_package_local_and_external_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": "import json\nimport pkg.b.deep\nfrom pkg import c\nfrom pkg import missing\n",
                "pkg/b.py": "import requests\n",
                "pkg/c.py": "def f():\n    import pkg.a\n",
            }
        )
        self.assertEqual(graph.edges["pkg.a"], ["pkg", "pkg.b", "pkg.c"])
        self.assertEqual(graph.edges["pkg.b"], [])
        self.assertEqual(graph.edges["pkg.c"], ["pkg.a"])

    def test_self_import_ignored(self) -> None:
        graph = build_graph_from_sources({"solo.py": "import solo\n"})
        self.assertEqual(graph.edges["solo"], [])
        self.assertEqual(graph.edge_count, 0)


class TestSyntaxErrors(unittest.TestCase):
    def test_syntax_error_recorded_and_node_kept(self) -> None:
        graph = build_graph_from_sources(
            {"pkg/__init__.py": "", "pkg/bad.py": "def broken(:\n", "pkg/good.py": "from . import bad\n"}
        )
        self.assertIn("pkg.bad", graph.modules)
        self.assertEqual(graph.edges["pkg.bad"], [])
        self.assertEqual(graph.edges["pkg.good"], ["pkg.bad"])
        self.assertEqual(len(graph.errors), 1)
        self.assertEqual(graph.errors[0]["path"], "pkg/bad.py")
        self.assertTrue(graph.errors[0]["error"].startswith("SyntaxError"))

    def test_extract_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            extract_import_targets("import (", "m", False)

    def test_summary_lists_errors(self) -> None:
        graph = build_graph_from_sources({"a.py": "x = (\n", "b.py": "import a\n"})
        summary = build_summary(graph)
        self.assertEqual([e["path"] for e in summary["errors"]], ["a.py"])
        self.assertEqual(summary["waves"], [["a"], ["b"]])


class TestDiamond(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources(DIAMOND)

    def test_edges(self) -> None:
        self.assertEqual(self.graph.edges["app.top"], ["app.left", "app.right"])
        self.assertEqual(self.graph.edges["app.left"], ["app.base"])
        self.assertEqual(self.graph.edges["app.right"], ["app.base"])
        self.assertEqual(self.graph.edges["app.base"], [])

    def test_waves(self) -> None:
        self.assertEqual(
            plan_waves(self.graph.edges),
            [["app", "app.base"], ["app.left", "app.right"], ["app.top"]],
        )

    def test_no_cycles(self) -> None:
        self.assertEqual(find_cycles(self.graph.edges), [])

    def test_impact_of_base(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph.edges, ["app.base"]),
            ["app.base", "app.left", "app.right", "app.top"],
        )

    def test_impact_of_branch_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph.edges, ["app.left"]), ["app.left", "app.top"])


class TestCycles(unittest.TestCase):
    def test_canonical_components(self) -> None:
        edges = {"c": ["a"], "a": ["b"], "b": ["c"], "z": ["y"], "y": ["z"], "m": []}
        self.assertEqual(find_cycles(edges), [["a", "b", "c"], ["y", "z"]])

    def test_self_loop_is_cycle(self) -> None:
        self.assertEqual(find_cycles({"a": ["a"], "b": ["a"]}), [["a"]])

    def test_order_independent(self) -> None:
        one = {"a": ["b"], "b": ["a", "c"], "c": []}
        two = {"c": [], "b": ["c", "a"], "a": ["b"]}
        self.assertEqual(find_cycles(one), find_cycles(two))
        self.assertEqual(plan_waves(one), plan_waves(two))

    def test_cycle_members_share_wave(self) -> None:
        edges = {"leaf": [], "a": ["b", "leaf"], "b": ["a"], "top": ["a"]}
        self.assertEqual(plan_waves(edges), [["leaf"], ["a", "b"], ["top"]])

    def test_cycle_from_source_graph(self) -> None:
        graph = build_graph_from_sources(
            {"p/__init__.py": "", "p/x.py": "from . import y\n", "p/y.py": "from .x import thing\n"}
        )
        self.assertEqual(find_cycles(graph.edges), [["p.x", "p.y"]])

    def test_deep_chain_no_recursion_error(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        self.assertEqual(len(strongly_connected_components(edges)), 5001)
        self.assertEqual(len(plan_waves(edges)), 5001)

    def test_undeclared_targets_become_nodes(self) -> None:
        self.assertEqual(plan_waves({"a": ["b"]}), [["b"], ["a"]])


class TestTransitiveImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources(
            {
                "core.py": "",
                "mid.py": "import core\n",
                "api.py": "import mid\n",
                "cli.py": "import api\n",
                "other.py": "",
                "tool.py": "import other\n",
            }
        )

    def test_chain(self) -> None:
        self.assertEqual(impacted_modules(self.graph.edges, ["core"]), ["api", "cli", "core", "mid"])

    def test_multiple_changes_and_unknown_paths(self) -> None:
        summary = build_summary(self.graph, ["./mid.py", "other.py", "docs/readme.md"])
        self.assertEqual(summary["changed_modules"], ["mid", "other"])
        self.assertEqual(summary["unknown_changed_paths"], ["docs/readme.md"])
        self.assertEqual(summary["impacted_modules"], ["api", "cli", "mid", "other", "tool"])
        self.assertEqual(summary["impacted_waves"], [["mid", "other"], ["api", "tool"], ["cli"]])

    def test_leaf_change(self) -> None:
        self.assertEqual(impacted_modules(self.graph.edges, ["cli"]), ["cli"])
        self.assertEqual(impacted_modules(self.graph.edges, ["nope"]), [])

    def test_impact_through_cycle(self) -> None:
        edges = {"a": ["b"], "b": ["a"], "c": ["a"], "d": []}
        self.assertEqual(impacted_modules(edges, ["b"]), ["a", "b", "c"])

    def test_resolve_by_module_name(self) -> None:
        self.assertEqual(resolve_changed_paths(["core"], self.graph.modules), (["core"], []))


class TestSummaryAndJson(unittest.TestCase):
    def test_summary_keys_and_json(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        summary = build_summary(graph, ["app/base.py"])
        for key in ("node_count", "edge_count", "cycles", "waves", "impacted_modules"):
            self.assertIn(key, summary)
        self.assertEqual(summary["node_count"], 5)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        text = summary_to_json(summary)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(build_summary(build_graph_from_sources(DIAMOND), ["app/base.py"])))

    def test_summary_without_changes(self) -> None:
        summary = build_summary(build_graph_from_sources({"a.py": ""}))
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["waves"], [["a"]])


class TestFilesystem(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str = "") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")

    def test_build_from_disk(self) -> None:
        self.write("src/pkg/__init__.py")
        self.write("src/pkg/a.py", "from .b import x\n")
        self.write("src/pkg/b.py", "")
        self.write("src/pkg/__pycache__/junk.py", "import pkg.a\n")
        self.write("src/.hidden/h.py", "import pkg\n")
        self.write("src/pkg/broken.py", "if:\n")
        graph = build_dependency_graph(self.root)
        self.assertEqual(sorted(graph.modules), ["pkg", "pkg.a", "pkg.b", "pkg.broken"])
        self.assertEqual(graph.modules["pkg.a"], "src/pkg/a.py")
        self.assertEqual(graph.edges["pkg.a"], ["pkg.b"])
        self.assertEqual([e["path"] for e in graph.errors], ["src/pkg/broken.py"])
        summary = build_summary(graph, ["src/pkg/b.py"])
        self.assertEqual(summary["impacted_modules"], ["pkg.a", "pkg.b"])

    def test_missing_dir(self) -> None:
        graph = build_dependency_graph(self.root / "nope")
        self.assertEqual(graph.node_count, 0)
        self.assertEqual(build_summary(graph)["waves"], [])


if __name__ == "__main__":
    unittest.main()
