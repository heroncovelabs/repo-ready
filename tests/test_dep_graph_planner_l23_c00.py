import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_c00 import (
    build_graph_from_directory,
    build_graph_from_sources,
    extract_import_names,
    module_name_for_path,
    resolve_internal,
)
from repo_ready.dep_graph_planner_l23_c00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    modules_for_paths,
    plan_impacted_waves,
    plan_waves,
    strongly_connected_components,
    summary_to_json,
)

DIAMOND = {
    "pkg/__init__.py": "",
    "pkg/base.py": "import os\n",
    "pkg/left.py": "from pkg import base\n",
    "pkg/right.py": "from . import base\n",
    "pkg/top.py": "from .left import thing\nfrom .right import other\n",
}


class TestModuleNames(unittest.TestCase):
    def test_paths_map_to_modules(self) -> None:
        self.assertEqual(module_name_for_path("pkg/a.py"), "pkg.a")
        self.assertEqual(module_name_for_path("./pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("pkg\\sub\\b.py"), "pkg.sub.b")
        self.assertEqual(module_name_for_path("top.py"), "top")

    def test_invalid_paths_are_rejected(self) -> None:
        for path in ("README.md", "../escape.py", "/abs/mod.py", "my-pkg/a.py", "__init__.py"):
            with self.subTest(path=path):
                self.assertIsNone(module_name_for_path(path))


class TestExtraction(unittest.TestCase):
    def test_absolute_imports(self) -> None:
        names = extract_import_names("import a.b\nfrom c import d, e\n", "m")
        self.assertEqual(names, {"a.b", "c.d", "c.e"})

    def test_relative_imports_in_module(self) -> None:
        source = "from . import sib\nfrom .. import up\nfrom ..other import x\n"
        names = extract_import_names(source, "pkg.sub.mod")
        self.assertEqual(names, {"pkg.sub.sib", "pkg.up", "pkg.other.x"})

    def test_relative_imports_in_package_init(self) -> None:
        names = extract_import_names("from .child import f\n", "pkg.sub", is_package=True)
        self.assertEqual(names, {"pkg.sub.child.f"})

    def test_relative_import_beyond_top_level_is_dropped(self) -> None:
        self.assertEqual(extract_import_names("from .. import x\n", "pkg.mod"), set())
        self.assertEqual(extract_import_names("from . import x\n", "top"), set())

    def test_star_and_nested_imports(self) -> None:
        source = "def f():\n    from .helpers import *\n"
        self.assertEqual(extract_import_names(source, "pkg.mod"), {"pkg.helpers"})

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            extract_import_names("def broken(:\n", "m")

    def test_resolve_internal_prefers_longest_module(self) -> None:
        known = {"pkg", "pkg.sub"}
        self.assertEqual(resolve_internal("pkg.sub.func", known), "pkg.sub")
        self.assertEqual(resolve_internal("pkg.other", known), "pkg")
        self.assertIsNone(resolve_internal("os.path", known))


class TestGraphBuilding(unittest.TestCase):
    def test_diamond_edges(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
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
        self.assertEqual(graph.syntax_errors, ())

    def test_package_import_resolves_to_init(self) -> None:
        graph = build_graph_from_sources({"pkg/__init__.py": "", "app.py": "import pkg.missing\n"})
        self.assertEqual(graph.edges["app"], ("pkg",))

    def test_self_import_is_ignored(self) -> None:
        graph = build_graph_from_sources({"pkg/__init__.py": "from . import helper\n"})
        self.assertEqual(graph.edges["pkg"], ())

    def test_syntax_errors_are_reported(self) -> None:
        graph = build_graph_from_sources({"good.py": "import bad\n", "bad.py": "x = (\n"})
        self.assertEqual(graph.syntax_errors, ("bad.py",))
        self.assertEqual(graph.edges, {"bad": (), "good": ("bad",)})

    def test_duplicate_module_first_path_wins(self) -> None:
        graph = build_graph_from_sources({"pkg/__init__.py": "", "pkg.py": ""})
        self.assertEqual(graph.modules, {"pkg": "pkg.py"})

    def test_directory_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in DIAMOND.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text, encoding="utf-8")
            (root / "pkg" / "__pycache__").mkdir()
            (root / "pkg" / "__pycache__" / "junk.py").write_text("import pkg\n", encoding="utf-8")
            (root / "pkg" / "binary.py").write_bytes(b"\xff\xfe")
            graph = build_graph_from_directory(root)
        self.assertEqual(graph.edges, {**build_graph_from_sources(DIAMOND).edges, "pkg.binary": ()})
        self.assertEqual(graph.syntax_errors, ("pkg/binary.py",))

    def test_directory_scan_requires_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_graph_from_directory("/nonexistent/dep-graph-root")


class TestCycles(unittest.TestCase):
    def test_acyclic_graph_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles(build_graph_from_sources(DIAMOND).edges), [])

    def test_cycles_are_canonical(self) -> None:
        edges = {"c": ["a"], "a": ["b"], "b": ["c"], "z": ["y"], "y": ["z"], "solo": []}
        self.assertEqual(find_cycles(edges), [["a", "b", "c"], ["y", "z"]])

    def test_self_loop_is_a_cycle(self) -> None:
        self.assertEqual(find_cycles({"a": ["a"], "b": ["a"]}), [["a"]])

    def test_components_include_singletons_and_unknown_targets(self) -> None:
        self.assertEqual(
            strongly_connected_components({"a": ["b", "ext"], "b": ["a"]}),
            [["a", "b"], ["ext"]],
        )

    def test_cycles_detected_from_source(self) -> None:
        graph = build_graph_from_sources(
            {"pkg/__init__.py": "", "pkg/a.py": "from . import b\n", "pkg/b.py": "from .a import f\n"}
        )
        self.assertEqual(find_cycles(graph.edges), [["pkg.a", "pkg.b"]])


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        self.assertEqual(
            plan_waves(build_graph_from_sources(DIAMOND).edges),
            [["pkg", "pkg.base"], ["pkg.left", "pkg.right"], ["pkg.top"]],
        )

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"app": ["a"], "a": ["b"], "b": ["a", "base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["a", "b"], ["app"]])

    def test_waves_are_independent_of_input_order(self) -> None:
        edges = {"d": ["b", "c"], "c": ["a"], "b": ["a"], "a": []}
        reordered = {key: list(reversed(edges[key])) for key in sorted(edges)}
        self.assertEqual(plan_waves(edges), plan_waves(reordered))
        self.assertEqual(plan_waves(edges), [["a"], ["b", "c"], ["d"]])

    def test_every_module_appears_once(self) -> None:
        edges = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["c"], "e": []}
        flat = [module for wave in plan_waves(edges) for module in wave]
        self.assertEqual(sorted(flat), ["a", "b", "c", "d", "e"])
        self.assertEqual(len(flat), len(set(flat)))

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources(
            {
                **DIAMOND,
                "app/__init__.py": "",
                "app/main.py": "from pkg.top import run\n",
                "tools/lint.py": "import pkg.right\n",
            }
        )

    def test_paths_map_to_modules(self) -> None:
        self.assertEqual(
            modules_for_paths(self.graph, ["./pkg/left.py", "docs/readme.md", "pkg\\base.py"]),
            ["pkg.base", "pkg.left"],
        )

    def test_transitive_impact(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["pkg/base.py"]),
            ["app.main", "pkg.base", "pkg.left", "pkg.right", "pkg.top", "tools.lint"],
        )

    def test_leaf_change_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["app/main.py"]), ["app.main"])
        self.assertEqual(
            impacted_modules(self.graph, ["pkg/left.py"]), ["app.main", "pkg.left", "pkg.top"]
        )

    def test_unknown_paths_impact_nothing(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["missing.py", "notes.txt"]), [])
        self.assertEqual(impacted_modules(self.graph, []), [])

    def test_impact_through_cycle(self) -> None:
        graph = build_graph_from_sources(
            {"a.py": "import b\n", "b.py": "import a\n", "c.py": "import b\n", "d.py": ""}
        )
        self.assertEqual(impacted_modules(graph, ["a.py"]), ["a", "b", "c"])

    def test_impacted_waves_are_ordered(self) -> None:
        self.assertEqual(
            plan_impacted_waves(self.graph, ["pkg/right.py", "pkg/left.py"]),
            [["pkg.left", "pkg.right"], ["pkg.top", "tools.lint"], ["app.main"]],
        )


class TestSummary(unittest.TestCase):
    def test_summary_fields(self) -> None:
        graph = build_graph_from_sources({**DIAMOND, "broken.py": "if True\n"})
        summary = build_summary(graph, ["pkg/right.py"])
        self.assertEqual(summary["node_count"], 6)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(
            summary["waves"], [["broken", "pkg", "pkg.base"], ["pkg.left", "pkg.right"], ["pkg.top"]]
        )
        self.assertEqual(summary["impacted_modules"], ["pkg.right", "pkg.top"])
        self.assertEqual(summary["impacted_waves"], [["pkg.right"], ["pkg.top"]])
        self.assertEqual(summary["syntax_errors"], ["broken.py"])

    def test_summary_without_changes(self) -> None:
        summary = build_summary(build_graph_from_sources(DIAMOND))
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])

    def test_json_round_trip_is_deterministic(self) -> None:
        graph = build_graph_from_sources({"a.py": "import b\n", "b.py": "import a\n"})
        summary = build_summary(graph, ["b.py"])
        text = summary_to_json(summary)
        self.assertEqual(text, summary_to_json(build_summary(graph, ["b.py"])))
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(json.loads(text)["cycles"], [["a", "b"]])
        self.assertTrue(text.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
