import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_a00 import build_dependency_graph, module_name_for
from repo_ready.dep_graph_planner_l23_a00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    plan_waves,
    strongly_connected_components,
    summary_to_json,
)


class RepoTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, text: str = "") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")


class TestModuleNames(unittest.TestCase):
    def test_package_init_and_module(self) -> None:
        self.assertEqual(module_name_for("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for("pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for("pkg\\mod.py"), "pkg.mod")


class TestExtraction(RepoTestCase):
    def test_diamond(self) -> None:
        self.write("pkg/__init__.py")
        self.write("pkg/base.py", "import os\n")
        self.write("pkg/left.py", "from pkg import base\n")
        self.write("pkg/right.py", "import pkg.base\n")
        self.write("pkg/top.py", "from pkg.left import thing\nfrom pkg import right\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(
            graph.edges,
            {
                "pkg": (),
                "pkg.base": (),
                "pkg.left": ("pkg.base",),
                "pkg.right": ("pkg.base",),
                "pkg.top": ("pkg.left", "pkg.right"),
            },
        )
        self.assertEqual(plan_waves(graph.edges), [["pkg", "pkg.base"], ["pkg.left", "pkg.right"], ["pkg.top"]])

    def test_relative_imports(self) -> None:
        self.write("pkg/__init__.py", "from .core import Engine\n")
        self.write("pkg/core.py", "from . import util\nfrom .sub.leaf import x\n")
        self.write("pkg/util.py")
        self.write("pkg/sub/__init__.py", "from .. import util\n")
        self.write("pkg/sub/leaf.py", "from ..core import Engine\nfrom ... import outside\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.sub.leaf", "pkg.util"))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.leaf"], ("pkg.core",))

    def test_external_self_and_local_imports(self) -> None:
        self.write("app.py", "import json\nimport app\n\ndef f():\n    import helpers.text\n")
        self.write("helpers/__init__.py")
        self.write("helpers/text.py", "from helpers import *\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(graph.edges["app"], ("helpers.text",))
        self.assertEqual(graph.edges["helpers.text"], ("helpers",))

    def test_syntax_error_is_reported_without_edges(self) -> None:
        self.write("good.py", "import bad\n")
        self.write("bad.py", "def broken(:\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(graph.syntax_errors, ("bad.py",))
        self.assertEqual(graph.edges, {"bad": (), "good": ("bad",)})

    def test_skips_cache_and_hidden_dirs(self) -> None:
        self.write("mod.py")
        self.write("__pycache__/mod.py")
        self.write(".venv/lib.py")

        self.assertEqual(build_dependency_graph(self.root).modules, {"mod": "mod.py"})

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_dependency_graph(self.root / "missing")


class TestCycles(unittest.TestCase):
    def test_canonical_sorted_components(self) -> None:
        edges = {"d": ["c"], "c": ["d", "a"], "a": ["b"], "b": ["a"], "e": ["e"], "f": []}

        self.assertEqual(find_cycles(edges), [["a", "b"], ["c", "d"], ["e"]])
        self.assertEqual(strongly_connected_components(edges), [["a", "b"], ["c", "d"], ["e"], ["f"]])

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = {"x": ["y"], "y": ["z"], "z": ["x"]}
        backward = dict(reversed(list(forward.items())))

        self.assertEqual(find_cycles(forward), [["x", "y", "z"]])
        self.assertEqual(find_cycles(backward), find_cycles(forward))

    def test_acyclic_graph_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles({"a": ["b"], "b": []}), [])

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"app": ["a"], "a": ["b"], "b": ["a", "base"], "base": []}

        self.assertEqual(plan_waves(edges), [["base"], ["a", "b"], ["app"]])


class TestWaves(unittest.TestCase):
    def test_waves_are_sorted_and_include_targets(self) -> None:
        edges = {"zeta": ["alpha"], "beta": ["alpha"], "gamma": []}

        self.assertEqual(plan_waves(edges), [["alpha", "gamma"], ["beta", "zeta"]])

    def test_restricted_waves_keep_full_order(self) -> None:
        edges = {"c": ["b"], "b": ["a"], "a": []}

        self.assertEqual(plan_waves(edges, only=["c", "a"]), [["a"], ["c"]])


class TestImpact(RepoTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("pkg/__init__.py")
        self.write("pkg/base.py")
        self.write("pkg/mid.py", "from . import base\n")
        self.write("pkg/top.py", "from .mid import x\n")
        self.write("pkg/other.py")
        self.graph = build_dependency_graph(self.root)

    def test_transitive_importers(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["pkg/base.py"]), ["pkg.base", "pkg.mid", "pkg.top"])

    def test_leaf_change_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["pkg/top.py"]), ["pkg.top"])

    def test_unknown_and_windows_paths(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["README.md", "pkg\\other.py", "./pkg/mid.py"]), ["pkg.mid", "pkg.other", "pkg.top"])

    def test_no_changes(self) -> None:
        self.assertEqual(impacted_modules(self.graph, []), [])


class TestSummary(RepoTestCase):
    def test_summary_and_json(self) -> None:
        self.write("a.py", "import b\n")
        self.write("b.py", "import a\nimport c\n")
        self.write("c.py")
        self.write("d.py", "import c\n")
        graph = build_dependency_graph(self.root)

        summary = build_summary(graph, ["c.py"])

        self.assertEqual(
            summary,
            {
                "node_count": 4,
                "edge_count": 4,
                "cycles": [["a", "b"]],
                "waves": [["c"], ["a", "b", "d"]],
                "impacted_modules": ["a", "b", "c", "d"],
                "impacted_waves": [["c"], ["a", "b", "d"]],
                "syntax_errors": [],
            },
        )
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(build_summary(build_dependency_graph(self.root), ["c.py"])))


if __name__ == "__main__":
    unittest.main()
