import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_a00 import (
    build_dependency_graph,
    build_graph_from_sources,
    extract_imports,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_a00 import (
    build_summary,
    changed_modules,
    find_cycles,
    impacted_modules,
    plan_waves,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/base.py": "import os\n",
    "app/left.py": "from app import base\n",
    "app/right.py": "from .base import thing\n",
    "app/top.py": "from . import left, right\n",
}


class ModuleNameTests(unittest.TestCase):
    def test_maps_modules_and_packages(self) -> None:
        self.assertEqual(module_name_for_path("pkg/a.py"), ("pkg.a", False))
        self.assertEqual(module_name_for_path("./pkg/__init__.py"), ("pkg", True))
        self.assertEqual(module_name_for_path("pkg\\sub\\b.py"), ("pkg.sub.b", False))

    def test_rejects_non_python_and_unimportable_paths(self) -> None:
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("scripts/my-tool.py"))
        self.assertIsNone(module_name_for_path("__init__.py"))


class ExtractImportsTests(unittest.TestCase):
    def test_absolute_imports_include_from_targets(self) -> None:
        source = "import os.path\nfrom pkg import a, b as c\nfrom pkg.mod import *\n"
        self.assertEqual(extract_imports(source, "main"), ["os.path", "pkg", "pkg.a", "pkg.b", "pkg.mod"])

    def test_relative_imports_from_module(self) -> None:
        source = "from . import sibling\nfrom .. import top\nfrom ..other import name\n"
        self.assertEqual(
            extract_imports(source, "pkg.sub.mod"),
            ["pkg", "pkg.other", "pkg.other.name", "pkg.sub", "pkg.sub.sibling", "pkg.top"],
        )

    def test_relative_imports_from_package_init(self) -> None:
        self.assertEqual(extract_imports("from .core import run\n", "pkg", is_package=True), ["pkg.core", "pkg.core.run"])

    def test_relative_import_beyond_top_level_is_skipped(self) -> None:
        self.assertEqual(extract_imports("from .. import x\nfrom . import y\n", "pkg.mod"), ["pkg", "pkg.y"])
        self.assertEqual(extract_imports("from . import x\n", "toplevel"), [])

    def test_imports_nested_in_functions_are_found(self) -> None:
        source = "def f():\n    import pkg.lazy\n"
        self.assertEqual(extract_imports(source, "main"), ["pkg.lazy"])

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            extract_imports("def broken(:\n", "main")


class BuildGraphTests(unittest.TestCase):
    def test_diamond_resolves_only_local_modules(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            graph.dependencies,
            {
                "app": (),
                "app.base": (),
                "app.left": ("app", "app.base"),
                "app.right": ("app.base",),
                "app.top": ("app", "app.left", "app.right"),
            },
        )
        self.assertEqual(graph.modules["app"], "app/__init__.py")
        self.assertEqual(graph.edge_count, 6)
        self.assertEqual(graph.errors, {})

    def test_submodule_import_resolves_to_longest_local_prefix(self) -> None:
        graph = build_graph_from_sources(
            {"pkg/__init__.py": "", "pkg/a.py": "", "main.py": "import pkg.a.missing\nimport pkg.unknown\n"}
        )
        self.assertEqual(graph.dependencies["main"], ("pkg", "pkg.a"))

    def test_self_import_is_dropped(self) -> None:
        graph = build_graph_from_sources({"pkg/__init__.py": "from . import helper\nhelper = 1\n"})
        self.assertEqual(graph.dependencies, {"pkg": ()})

    def test_syntax_error_keeps_node_and_reports(self) -> None:
        graph = build_graph_from_sources({"good.py": "import bad\n", "bad.py": "import good\ndef f(:\n"})
        self.assertEqual(graph.dependencies, {"bad": (), "good": ("bad",)})
        self.assertEqual(list(graph.errors), ["bad.py"])
        self.assertIn("SyntaxError", graph.errors["bad.py"])
        self.assertIn("line 2", graph.errors["bad.py"])

    def test_scans_directory_and_skips_hidden_and_cache_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, source in DIAMOND.items():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(source, encoding="utf-8")
            for skipped in (".venv/x.py", "app/__pycache__/y.py"):
                (root / skipped).parent.mkdir(parents=True, exist_ok=True)
                (root / skipped).write_text("import app.top\n", encoding="utf-8")
            (root / "app/latin.py").write_bytes(b"x = '\xff'\n")
            (root / "notes.txt").write_text("import app\n", encoding="utf-8")

            graph = build_dependency_graph(root)

        expected = build_graph_from_sources({**DIAMOND, "app/latin.py": ""})
        self.assertEqual(graph.modules, expected.modules)
        self.assertEqual(graph.dependencies, expected.dependencies)
        self.assertEqual(graph.errors, {"app/latin.py": "UnicodeDecodeError: file is not valid UTF-8"})


class CycleTests(unittest.TestCase):
    def test_acyclic_graph_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles(build_graph_from_sources(DIAMOND).dependencies), [])

    def test_cycles_are_canonical_and_sorted(self) -> None:
        graph = {"z": ["y"], "y": ["x"], "x": ["z"], "b": ["a"], "a": ["b", "c"], "c": [], "s": ["s"]}
        self.assertEqual(find_cycles(graph), [["a", "b"], ["s"], ["x", "y", "z"]])

    def test_cycles_independent_of_input_order(self) -> None:
        graph = {"a": ["b"], "b": ["c"], "c": ["a", "d"], "d": []}
        reordered = {node: list(reversed(graph[node])) for node in reversed(list(graph))}
        self.assertEqual(find_cycles(graph), find_cycles(reordered))

    def test_cycle_detected_from_source_imports(self) -> None:
        graph = build_graph_from_sources({"p/__init__.py": "", "p/a.py": "from .b import x\n", "p/b.py": "from . import a\n"})
        self.assertEqual(find_cycles(graph.dependencies), [["p.a", "p.b"]])

    def test_deep_chain_does_not_recurse(self) -> None:
        graph = {f"m{index:05d}": [f"m{index + 1:05d}"] for index in range(5000)}
        graph["m05000"] = ["m00000"]
        self.assertEqual(len(find_cycles(graph)[0]), 5001)


class WaveTests(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(plan_waves(graph.dependencies), [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])

    def test_waves_sorted_and_include_dependency_only_nodes(self) -> None:
        self.assertEqual(plan_waves({"z": ["ext"], "b": [], "a": ["b"]}), [["b", "ext"], ["a", "z"]])

    def test_cycle_members_share_a_wave(self) -> None:
        graph = {"a": ["b"], "b": ["a", "base"], "base": [], "top": ["a"]}
        self.assertEqual(plan_waves(graph), [["base"], ["a", "b"], ["top"]])

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])

    def test_string_dependencies_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_waves({"a": "b"})


class ImpactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources({**DIAMOND, "app/unrelated.py": "import app.base\n", "tool.py": ""})

    def test_changed_paths_are_normalized(self) -> None:
        self.assertEqual(changed_modules(self.graph, ["./app/left.py", "app\\right.py", "README.md"]), ["app.left", "app.right"])

    def test_transitive_impact_from_leaf(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["app/base.py"]),
            ["app.base", "app.left", "app.right", "app.top", "app.unrelated"],
        )

    def test_impact_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["app/right.py"]), ["app.right", "app.top"])
        self.assertEqual(impacted_modules(self.graph, ["tool.py"]), ["tool"])
        self.assertEqual(impacted_modules(self.graph, ["docs/index.md"]), [])

    def test_impact_through_cycle(self) -> None:
        graph = build_graph_from_sources({"a.py": "import b\n", "b.py": "import a\n", "c.py": "import b\n", "d.py": ""})
        self.assertEqual(impacted_modules(graph, ["a.py"]), ["a", "b", "c"])

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            impacted_modules(self.graph, "app/base.py")


class SummaryTests(unittest.TestCase):
    def test_summary_fields(self) -> None:
        graph = build_graph_from_sources({**DIAMOND, "app/broken.py": "import (\n"})
        summary = build_summary(graph, ["app/left.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 6)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["app", "app.base", "app.broken"], ["app.left", "app.right"], ["app.top"]])
        self.assertEqual(summary["changed_modules"], ["app.left"])
        self.assertEqual(summary["impacted_modules"], ["app.left", "app.top"])
        self.assertEqual(summary["impacted_waves"], [["app.left"], ["app.top"]])
        self.assertEqual(list(summary["errors"]), ["app/broken.py"])

    def test_summary_without_changes_and_with_cycle(self) -> None:
        graph = build_graph_from_sources({"a.py": "import b\n", "b.py": "import a\n"})
        summary = build_summary(graph)
        self.assertEqual(summary["cycles"], [["a", "b"]])
        self.assertEqual(summary["waves"], [["a", "b"]])
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])

    def test_json_round_trip_and_stable(self) -> None:
        summary = build_summary(build_graph_from_sources(DIAMOND), ["app/base.py"])
        text = summary_to_json(summary)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summary)
        reordered = build_summary(build_graph_from_sources(dict(reversed(list(DIAMOND.items())))), ["app/base.py"])
        self.assertEqual(summary_to_json(reordered), text)


if __name__ == "__main__":
    unittest.main()
