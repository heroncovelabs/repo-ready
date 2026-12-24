import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_d00 import (
    build_dependency_graph,
    extract_imports,
    module_name_for_path,
    scan_directory,
)
from repo_ready.dep_graph_planner_l23_d00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    impacted_waves,
    plan_waves,
    strongly_connected_components,
    summary_to_json,
)


class TestModuleNames(unittest.TestCase):
    def test_paths_map_to_modules(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), ("pkg.mod", False))
        self.assertEqual(module_name_for_path("pkg/__init__.py"), ("pkg", True))
        self.assertEqual(module_name_for_path("./top.py"), ("top", False))
        self.assertEqual(module_name_for_path("pkg\\win.py"), ("pkg.win", False))

    def test_non_modules_are_rejected(self) -> None:
        for path in ("README.md", "bad-name/x.py", "../x.py", "/abs/x.py", "__init__.py"):
            self.assertIsNone(module_name_for_path(path), path)


class TestExtraction(unittest.TestCase):
    def test_raw_imports_without_known_modules(self) -> None:
        source = "import os, json.decoder\nfrom collections import abc\nfrom . import sib\n"
        self.assertEqual(
            extract_imports(source, "pkg.mod"),
            ["collections", "json.decoder", "os", "pkg"],
        )

    def test_relative_imports_resolve(self) -> None:
        known = {"pkg", "pkg.a", "pkg.sub", "pkg.sub.b", "pkg.sub.c"}
        source = "from . import c\nfrom .. import a\nfrom ..a import thing\nfrom .c import *\n"
        self.assertEqual(
            extract_imports(source, "pkg.sub.b", known_modules=known),
            ["pkg.a", "pkg.sub.c"],
        )

    def test_relative_import_from_package_init(self) -> None:
        known = {"pkg", "pkg.a"}
        self.assertEqual(extract_imports("from .a import x\n", "pkg", is_package=True, known_modules=known), ["pkg.a"])

    def test_relative_import_beyond_top_is_ignored(self) -> None:
        self.assertEqual(extract_imports("from ... import x\n", "pkg.mod", known_modules={"pkg"}), [])

    def test_longest_internal_prefix_and_function_local(self) -> None:
        known = {"pkg", "pkg.util"}
        source = "def f():\n    import pkg.util.deep.thing\n    from pkg import missing\n"
        self.assertEqual(extract_imports(source, "app", known_modules=known), ["pkg", "pkg.util"])

    def test_self_import_ignored(self) -> None:
        self.assertEqual(extract_imports("import pkg.mod\n", "pkg.mod", known_modules={"pkg.mod"}), [])

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            extract_imports("def (:\n", "bad")


class TestBuildGraph(unittest.TestCase):
    def test_package_local_graph_and_syntax_errors(self) -> None:
        graph = build_dependency_graph(
            {
                "pkg/__init__.py": "from .core import run\n",
                "pkg/core.py": "import os\nfrom pkg import helpers\n",
                "pkg/helpers.py": "",
                "pkg/broken.py": "import pkg.core\ndef (:\n",
                "notes.txt": "ignored",
            }
        )
        self.assertEqual(
            graph.modules,
            {
                "pkg": "pkg/__init__.py",
                "pkg.broken": "pkg/broken.py",
                "pkg.core": "pkg/core.py",
                "pkg.helpers": "pkg/helpers.py",
            },
        )
        self.assertEqual(
            graph.edges,
            {"pkg": ["pkg.core"], "pkg.broken": [], "pkg.core": ["pkg.helpers"], "pkg.helpers": []},
        )
        self.assertEqual(graph.parse_errors, ["pkg/broken.py"])
        self.assertEqual((graph.node_count, graph.edge_count), (4, 2))

    def test_duplicate_module_first_path_wins(self) -> None:
        graph = build_dependency_graph({"pkg/__init__.py": "", "pkg.py": "import os\n"})
        self.assertEqual(graph.modules, {"pkg": "pkg.py"})

    def test_scan_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "__init__.py").write_text("")
            (root / "pkg" / "a.py").write_text("from . import b\n")
            (root / "pkg" / "b.py").write_text("")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "x.py").write_text("")
            (root / ".hidden").mkdir()
            (root / ".hidden" / "y.py").write_text("")
            sources = scan_directory(root)
            self.assertEqual(sorted(sources), ["pkg/__init__.py", "pkg/a.py", "pkg/b.py"])
            self.assertEqual(build_dependency_graph(sources).edges["pkg.a"], ["pkg.b"])
        with self.assertRaises(NotADirectoryError):
            scan_directory(Path(tmp) / "missing")


DIAMOND = {"app": ["left", "right"], "left": ["base"], "right": ["base"], "base": []}


class TestCyclesAndWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        self.assertEqual(plan_waves(DIAMOND), [["base"], ["left", "right"], ["app"]])
        self.assertEqual(find_cycles(DIAMOND), [])

    def test_waves_sorted_and_deterministic(self) -> None:
        graph = {"z": [], "a": [], "m": ["z", "a"], "b": ["z"]}
        reordered = dict(reversed(list(graph.items())))
        self.assertEqual(plan_waves(graph), [["a", "z"], ["b", "m"]])
        self.assertEqual(plan_waves(reordered), plan_waves(graph))

    def test_implicit_targets_become_nodes(self) -> None:
        self.assertEqual(plan_waves({"a": ["b"]}), [["b"], ["a"]])

    def test_cycles_are_canonical(self) -> None:
        graph = {"c": ["a"], "a": ["b"], "b": ["c"], "d": ["c", "e"], "e": ["d"], "f": ["f"], "g": []}
        self.assertEqual(find_cycles(graph), [["a", "b", "c"], ["d", "e"], ["f"]])
        self.assertEqual(
            strongly_connected_components(graph),
            [["a", "b", "c"], ["d", "e"], ["f"], ["g"]],
        )

    def test_cycles_share_a_wave(self) -> None:
        graph = {"a": ["b"], "b": ["a", "base"], "base": [], "top": ["a"]}
        self.assertEqual(plan_waves(graph), [["base"], ["a", "b"], ["top"]])

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])

    def test_deep_chain_is_iterative(self) -> None:
        graph = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        self.assertEqual(len(plan_waves(graph)), 5001)
        graph["m05000"] = ["m00000"]
        self.assertEqual(len(find_cycles(graph)[0]), 5001)


class TestImpact(unittest.TestCase):
    def test_transitive_impact(self) -> None:
        self.assertEqual(impacted_modules(DIAMOND, ["base.py"]), ["app", "base", "left", "right"])
        self.assertEqual(impacted_modules(DIAMOND, ["left.py"]), ["app", "left"])
        self.assertEqual(impacted_modules(DIAMOND, ["app.py"]), ["app"])

    def test_unknown_and_non_python_paths_ignored(self) -> None:
        self.assertEqual(impacted_modules(DIAMOND, ["README.md", "other.py"]), [])

    def test_impact_with_module_paths_and_cycles(self) -> None:
        graph = {"pkg.a": ["pkg.b"], "pkg.b": ["pkg.a"], "pkg.c": ["pkg.a"], "pkg.d": []}
        modules = {"pkg.a": "src/pkg/a.py", "pkg.b": "src/pkg/b.py", "pkg.c": "src/pkg/c.py", "pkg.d": "src/pkg/d.py"}
        self.assertEqual(impacted_modules(graph, ["./src/pkg/b.py"], modules), ["pkg.a", "pkg.b", "pkg.c"])
        self.assertEqual(impacted_waves(graph, ["src/pkg/b.py"], modules), [["pkg.a", "pkg.b"], ["pkg.c"]])


class TestSummary(unittest.TestCase):
    def test_summary_from_dependency_graph(self) -> None:
        graph = build_dependency_graph(
            {
                "app.py": "import left, right\n",
                "left.py": "import base\n",
                "right.py": "from base import x\n",
                "base.py": "",
                "bad.py": "def (:\n",
            }
        )
        summary = build_summary(graph, ["base.py"])
        self.assertEqual(
            summary,
            {
                "node_count": 5,
                "edge_count": 4,
                "cycles": [],
                "waves": [["bad", "base"], ["left", "right"], ["app"]],
                "impacted_modules": ["app", "base", "left", "right"],
                "impacted_waves": [["base"], ["left", "right"], ["app"]],
                "parse_errors": ["bad.py"],
            },
        )
        text = summary_to_json(summary)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(build_summary(graph, ["base.py"])))

    def test_summary_from_mapping_without_changes(self) -> None:
        summary = build_summary({"a": ["b"], "b": ["a"]})
        self.assertEqual(summary["node_count"], 2)
        self.assertEqual(summary["edge_count"], 2)
        self.assertEqual(summary["cycles"], [["a", "b"]])
        self.assertEqual(summary["waves"], [["a", "b"]])
        self.assertEqual(summary["impacted_modules"], [])


if __name__ == "__main__":
    unittest.main()
