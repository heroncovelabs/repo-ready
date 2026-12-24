import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_a00 import (
    ModuleGraph,
    build_graph_from_sources,
    extract_imports,
    module_name_for_path,
    resolve_relative,
    scan_tree,
)
from repo_ready.dep_graph_planner_l23_a00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    impacted_waves,
    modules_for_paths,
    plan_waves,
    reverse_graph,
    strongly_connected_components,
    summary_to_json,
)


class TestModuleNames(unittest.TestCase):
    def test_paths(self) -> None:
        self.assertEqual(module_name_for_path("pkg/__init__.py"), ("pkg", True))
        self.assertEqual(module_name_for_path("pkg/sub/mod.py"), ("pkg.sub.mod", False))
        self.assertIsNone(module_name_for_path("__init__.py"))
        self.assertIsNone(module_name_for_path("pkg/readme.txt"))
        self.assertIsNone(module_name_for_path("../x.py"))
        self.assertIsNone(module_name_for_path("bad-name/x.py"))

    def test_resolve_relative(self) -> None:
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 1, "x"), "pkg.sub.x")
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 2, None), "pkg")
        self.assertEqual(resolve_relative("pkg.sub", True, 1, "leaf"), "pkg.sub.leaf")
        self.assertEqual(resolve_relative("pkg.sub", True, 2, "util"), "pkg.util")
        self.assertIsNone(resolve_relative("pkg.mod", False, 3, "x"))
        self.assertEqual(resolve_relative("pkg.mod", False, 0, "os"), "os")


class TestExtraction(unittest.TestCase):
    def test_relative_and_package_local(self) -> None:
        sources = {
            "pkg/__init__.py": "from .core import Engine\n",
            "pkg/core.py": "import os\nfrom pkg import util\n\ndef lazy():\n    import pkg.sub.leaf\n",
            "pkg/util.py": "import json\n",
            "pkg/sub/__init__.py": "",
            "pkg/sub/leaf.py": "from .. import util\nfrom ..util import helper\nfrom . import *\n",
        }
        graph = build_graph_from_sources(sources)
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.sub.leaf", "pkg.util"))
        self.assertEqual(graph.edges["pkg.sub.leaf"], ("pkg.sub", "pkg.util"))
        self.assertEqual(graph.edges["pkg.util"], ())
        self.assertEqual(graph.parse_errors, ())
        self.assertEqual(graph.modules["pkg"], "pkg/__init__.py")

    def test_external_and_self_imports_dropped(self) -> None:
        deps = extract_imports(
            "import os, pkg.a\nimport pkg.b as b\nfrom requests import get\nimport pkg.a.inner\n",
            "pkg.a",
            known_modules={"pkg", "pkg.a", "pkg.b"},
        )
        self.assertEqual(deps, ["pkg.b"])

    def test_relative_above_top_is_ignored(self) -> None:
        self.assertEqual(extract_imports("from ... import x\n", "pkg.mod", known_modules={"pkg"}), [])

    def test_syntax_error(self) -> None:
        with self.assertRaises(SyntaxError):
            extract_imports("def broken(:\n", "pkg.mod")
        graph = build_graph_from_sources({"pkg/__init__.py": "", "pkg/bad.py": "def broken(:\n"})
        self.assertEqual(graph.parse_errors, ("pkg/bad.py",))
        self.assertEqual(graph.edges["pkg.bad"], ())
        self.assertEqual(build_summary(graph)["parse_errors"], ["pkg/bad.py"])

    def test_duplicate_module_first_path_wins(self) -> None:
        graph = build_graph_from_sources({"pkg/__init__.py": "", "pkg.py": "import os\n"})
        self.assertEqual(graph.modules, {"pkg": "pkg.py"})


class TestScanTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def write(self, rel: str, text: str = "") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")

    def test_scan(self) -> None:
        self.write("src/app/__init__.py")
        self.write("src/app/a.py", "from . import b\n")
        self.write("src/app/b.py", "import app.c\n")
        self.write("src/app/c.py")
        self.write("src/app/__pycache__/junk.py", "import app.a\n")
        self.write("src/.hidden/x.py", "import app.a\n")
        graph = scan_tree(self.root)
        self.assertEqual(sorted(graph.edges), ["app", "app.a", "app.b", "app.c"])
        self.assertEqual(graph.edges["app.a"], ("app.b",))
        self.assertEqual(graph.edges["app.b"], ("app.c",))
        summary = build_summary(graph, ["src/app/c.py"])
        self.assertEqual(summary["changed_modules"], ["app.c"])
        self.assertEqual(summary["impacted_modules"], ["app.a", "app.b", "app.c"])
        self.assertEqual(summary["impacted_waves"], [["app.c"], ["app.b"], ["app.a"]])

    def test_invalid_dirs(self) -> None:
        with self.assertRaises(NotADirectoryError):
            scan_tree(self.root / "missing")
        with self.assertRaises(ValueError):
            scan_tree(self.root, package_dir="../x")
        with self.assertRaises(NotADirectoryError):
            scan_tree(self.root, package_dir="nope")


DIAMOND = {"top": ["left", "right"], "left": ["base"], "right": ["base"], "base": []}


class TestCycles(unittest.TestCase):
    def test_no_cycles_in_diamond(self) -> None:
        self.assertEqual(find_cycles(DIAMOND), [])
        self.assertEqual(len(strongly_connected_components(DIAMOND)), 4)

    def test_canonical_cycles(self) -> None:
        graph = {"c": ["a"], "a": ["b"], "b": ["c", "d"], "d": ["d"], "e": ["f"], "f": ["e"], "z": []}
        self.assertEqual(find_cycles(graph), [["a", "b", "c"], ["d"], ["e", "f"]])
        reordered = {k: list(reversed(v)) for k, v in reversed(list(graph.items()))}
        self.assertEqual(find_cycles(reordered), find_cycles(graph))

    def test_deep_chain_no_recursion_limit(self) -> None:
        graph = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        graph["m05000"] = ["m00000"]
        cycles = find_cycles(graph)
        self.assertEqual(len(cycles), 1)
        self.assertEqual(len(cycles[0]), 5001)


class TestWaves(unittest.TestCase):
    def test_diamond(self) -> None:
        self.assertEqual(plan_waves(DIAMOND), [["base"], ["left", "right"], ["top"]])

    def test_implicit_nodes_and_sorting(self) -> None:
        self.assertEqual(plan_waves({"b": ["x"], "a": ["x"]}), [["x"], ["a", "b"]])
        self.assertEqual(plan_waves({}), [])

    def test_cycles_share_wave(self) -> None:
        graph = {"app": ["a"], "a": ["b"], "b": ["a", "base"], "base": []}
        self.assertEqual(plan_waves(graph), [["base"], ["a", "b"], ["app"]])

    def test_every_dependency_in_earlier_wave(self) -> None:
        graph = {"a": ["b", "c"], "b": ["d"], "c": ["d", "e"], "d": [], "e": ["d"], "f": []}
        waves = plan_waves(graph)
        position = {m: i for i, wave in enumerate(waves) for m in wave}
        for node, deps in graph.items():
            for dep in deps:
                self.assertLess(position[dep], position[node])
        for wave in waves:
            self.assertEqual(wave, sorted(wave))
        self.assertEqual(sorted(position), sorted(graph))


class TestImpact(unittest.TestCase):
    def test_transitive_impact(self) -> None:
        self.assertEqual(impacted_modules(DIAMOND, ["base"]), ["base", "left", "right", "top"])
        self.assertEqual(impacted_modules(DIAMOND, ["left"]), ["left", "top"])
        self.assertEqual(impacted_modules(DIAMOND, ["top"]), ["top"])
        self.assertEqual(impacted_modules(DIAMOND, ["unknown"]), [])
        self.assertEqual(impacted_waves(DIAMOND, ["left"]), [["left"], ["top"]])

    def test_impact_through_cycle(self) -> None:
        graph = {"x": ["a"], "a": ["b"], "b": ["a"], "y": []}
        self.assertEqual(impacted_modules(graph, ["b"]), ["a", "b", "x"])

    def test_reverse_graph(self) -> None:
        self.assertEqual(reverse_graph(DIAMOND)["base"], ("left", "right"))

    def test_modules_for_paths(self) -> None:
        modules = {"pkg": "pkg/__init__.py", "pkg.a": "pkg/a.py"}
        self.assertEqual(
            modules_for_paths(["src/pkg/a.py", "pkg/__init__.py", "README.md", "other/b.py"], modules),
            ["pkg", "pkg.a"],
        )


class TestSummary(unittest.TestCase):
    def test_summary_and_json(self) -> None:
        graph = build_graph_from_sources({
            "pkg/__init__.py": "",
            "pkg/base.py": "",
            "pkg/left.py": "from . import base\n",
            "pkg/right.py": "from .base import thing\n",
            "pkg/top.py": "from pkg import left, right\n",
        })
        self.assertIsInstance(graph, ModuleGraph)
        summary = build_summary(graph, ["pkg/left.py"])
        self.assertEqual(summary["node_count"], 5)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["pkg", "pkg.base"], ["pkg.left", "pkg.right"], ["pkg.top"]])
        self.assertEqual(summary["impacted_modules"], ["pkg.left", "pkg.top"])
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(build_summary(graph, ["pkg/left.py"])))

    def test_summary_plain_mapping(self) -> None:
        summary = build_summary({"a.b": ["a"], "a": []}, ["a/__init__.py"])
        self.assertEqual(summary["changed_modules"], ["a"])
        self.assertEqual(summary["impacted_modules"], ["a", "a.b"])
        self.assertEqual(build_summary(DIAMOND)["impacted_modules"], [])


if __name__ == "__main__":
    unittest.main()
