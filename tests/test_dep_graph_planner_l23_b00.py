import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_b00 import (
    build_dependency_graph,
    extract_imports,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_b00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    modules_for_paths,
    plan_waves,
    summary_to_json,
)


def write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()


class TestExtraction(TreeTestCase):
    def test_module_name_for_path(self) -> None:
        self.assertEqual(module_name_for_path("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for_path("pkg\\mod.py"), "pkg.mod")

    def test_relative_imports(self) -> None:
        write_tree(
            self.root,
            {
                "pkg/__init__.py": "from .core import run\n",
                "pkg/core.py": "from . import util\nfrom .sub.leaf import x\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "",
                "pkg/sub/leaf.py": "from ..util import helper\nfrom .. import core\n",
            },
        )
        graph = build_dependency_graph(self.root)
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.sub.leaf", "pkg.util"))
        self.assertEqual(graph.edges["pkg.sub.leaf"], ("pkg.core", "pkg.util"))
        self.assertEqual(graph.edges["pkg.util"], ())

    def test_absolute_package_local_and_external_imports(self) -> None:
        write_tree(
            self.root,
            {
                "app/__init__.py": "",
                "app/a.py": "import os\nimport app.b.c\nfrom app import b\nimport json as j\n",
                "app/b/__init__.py": "",
                "app/b/c.py": "def f():\n    from app.a import thing\n",
            },
        )
        graph = build_dependency_graph(self.root)
        self.assertEqual(graph.edges["app.a"], ("app.b", "app.b.c"))
        self.assertEqual(graph.edges["app.b.c"], ("app.a",))

    def test_relative_import_beyond_top_level_is_ignored(self) -> None:
        known = {"top", "other"}
        self.assertEqual(extract_imports("from ... import other\n", "top", is_package=False, known=known), set())
        self.assertEqual(extract_imports("from . import other\n", "top", is_package=False, known=known), {"other"})

    def test_self_import_and_star_import(self) -> None:
        known = {"pkg", "pkg.a", "pkg.b"}
        source = "import pkg.a\nfrom .b import *\n"
        self.assertEqual(extract_imports(source, "pkg.a", is_package=False, known=known), {"pkg.b"})

    def test_syntax_error_is_reported_and_module_kept(self) -> None:
        write_tree(
            self.root,
            {
                "pkg/__init__.py": "",
                "pkg/bad.py": "def broken(:\n",
                "pkg/good.py": "from . import bad\n",
            },
        )
        graph = build_dependency_graph(self.root)
        self.assertEqual(graph.parse_errors, ("pkg/bad.py",))
        self.assertEqual(graph.edges["pkg.bad"], ())
        self.assertEqual(graph.edges["pkg.good"], ("pkg.bad",))
        with self.assertRaises(SyntaxError):
            extract_imports("def broken(:\n", "m", is_package=False, known=set())

    def test_skips_hidden_and_cache_dirs(self) -> None:
        write_tree(
            self.root,
            {
                "pkg/__init__.py": "",
                ".venv/lib.py": "",
                "pkg/__pycache__/stale.py": "",
            },
        )
        self.assertEqual(sorted(build_dependency_graph(self.root).modules), ["pkg"])

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_dependency_graph(self.root / "missing")


DIAMOND = {"top": ["left", "right"], "left": ["base"], "right": ["base"], "base": []}


class TestPlanner(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        self.assertEqual(plan_waves(DIAMOND), [["base"], ["left", "right"], ["top"]])
        self.assertEqual(find_cycles(DIAMOND), [])

    def test_waves_are_sorted_and_include_target_only_nodes(self) -> None:
        edges = {"z": ["ext"], "a": ["ext"], "m": []}
        self.assertEqual(plan_waves(edges), [["ext", "m"], ["a", "z"]])

    def test_cycles_are_canonical(self) -> None:
        edges = {
            "c": ["a"],
            "a": ["b"],
            "b": ["c"],
            "y": ["x"],
            "x": ["y"],
            "self": ["self"],
            "free": ["a"],
        }
        self.assertEqual(find_cycles(edges), [["a", "b", "c"], ["self"], ["x", "y"]])
        self.assertEqual(find_cycles(dict(reversed(list(edges.items())))), find_cycles(edges))

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"app": ["a"], "a": ["b"], "b": ["a", "base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["a", "b"], ["app"]])

    def test_long_chain_does_not_recurse(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        waves = plan_waves(edges)
        self.assertEqual(len(waves), 5001)
        self.assertEqual(waves[0], ["m05000"])
        self.assertEqual(find_cycles(edges), [])

    def test_transitive_impact(self) -> None:
        edges = {**DIAMOND, "cli": ["top"], "unrelated": []}
        self.assertEqual(impacted_modules(edges, ["base"]), ["base", "cli", "left", "right", "top"])
        self.assertEqual(impacted_modules(edges, ["left"]), ["cli", "left", "top"])
        self.assertEqual(impacted_modules(edges, ["cli", "missing"]), ["cli"])
        self.assertEqual(impacted_modules(edges, []), [])

    def test_impact_through_cycle(self) -> None:
        edges = {"a": ["b"], "b": ["a"], "c": ["a"], "d": []}
        self.assertEqual(impacted_modules(edges, ["b"]), ["a", "b", "c"])

    def test_restricted_waves(self) -> None:
        edges = {**DIAMOND, "cli": ["top"]}
        impacted = impacted_modules(edges, ["right"])
        self.assertEqual(plan_waves(edges, only=impacted), [["right"], ["top"], ["cli"]])


class TestSummary(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        write_tree(
            self.root,
            {
                "pkg/__init__.py": "",
                "pkg/base.py": "",
                "pkg/left.py": "from . import base\n",
                "pkg/right.py": "from .base import thing\n",
                "pkg/top.py": "from . import left, right\n",
                "pkg/ping.py": "from . import pong\n",
                "pkg/pong.py": "from . import ping\n",
                "pkg/broken.py": "if True\n",
            },
        )
        self.graph = build_dependency_graph(self.root)

    def test_modules_for_paths(self) -> None:
        changed = ["pkg/left.py", str(self.root / "pkg" / "base.py"), "nope.py", "/elsewhere/x.py"]
        self.assertEqual(modules_for_paths(self.graph, changed), ["pkg.base", "pkg.left"])

    def test_summary_and_json(self) -> None:
        summary = build_summary(self.graph, ["pkg/left.py"])
        self.assertEqual(summary["node_count"], 8)
        self.assertEqual(summary["edge_count"], 6)
        self.assertEqual(summary["cycles"], [["pkg.ping", "pkg.pong"]])
        self.assertEqual(
            summary["waves"],
            [
                ["pkg", "pkg.base", "pkg.broken", "pkg.ping", "pkg.pong"],
                ["pkg.left", "pkg.right"],
                ["pkg.top"],
            ],
        )
        self.assertEqual(summary["impacted_modules"], ["pkg.left", "pkg.top"])
        self.assertEqual(summary["impacted_waves"], [["pkg.left"], ["pkg.top"]])
        self.assertEqual(summary["parse_errors"], ["pkg/broken.py"])

        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(build_summary(build_dependency_graph(self.root), ["pkg/left.py"])))

    def test_summary_without_changes(self) -> None:
        summary = build_summary(self.graph)
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])


if __name__ == "__main__":
    unittest.main()
