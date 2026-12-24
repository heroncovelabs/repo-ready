import json
import unittest
import tempfile
from pathlib import Path

from repo_ready.dep_graph_ast_l23_d00 import (
    build_import_graph,
    modules_for_changed_paths,
    parse_module_imports,
)
from repo_ready.dep_graph_planner_l23_d00 import (
    find_cycles,
    impacted_modules,
    normalize_graph,
    plan_waves,
    summarize_graph,
    summary_to_json,
)

DIAMOND = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}


class TestParseModuleImports(unittest.TestCase):
    def test_relative_imports_resolve_against_package(self) -> None:
        source = "from . import b\nfrom ..x import y\nimport os.path\n"
        self.assertEqual(
            parse_module_imports(source, "pkg.sub.mod"),
            {"pkg.sub", "pkg.sub.b", "pkg.x", "pkg.x.y", "os.path"},
        )

    def test_package_init_resolves_relative_to_itself(self) -> None:
        self.assertEqual(parse_module_imports("from . import b\n", "pkg", is_package=True), {"pkg", "pkg.b"})

    def test_star_import_names_only_the_module(self) -> None:
        self.assertEqual(parse_module_imports("from os import *\n", "pkg.m"), {"os"})

    def test_import_inside_function_is_included(self) -> None:
        source = "def f():\n    import json\n"
        self.assertEqual(parse_module_imports(source, "pkg.m"), {"json"})

    def test_relative_import_above_top_level_is_ignored(self) -> None:
        self.assertEqual(parse_module_imports("from ... import z\n", "pkg.mod"), set())

    def test_bytes_source_is_accepted(self) -> None:
        self.assertEqual(parse_module_imports(b"import os\n", "pkg.m"), {"os"})

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            parse_module_imports("def broken(:\n", "pkg.m")

    def test_invalid_module_name_raises(self) -> None:
        for bad in ("", "1bad", "pkg..mod", "pkg-x"):
            with self.subTest(module=bad), self.assertRaises(ValueError):
                parse_module_imports("import os\n", bad)

    def test_invalid_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            parse_module_imports(5, "pkg.m")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_module_imports("import os\n", "pkg.m", is_package="yes")  # type: ignore[arg-type]


class TestBuildImportGraph(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        pkg = self.root / "src" / "pkg"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "a.py").write_text("from . import b\nfrom .b import x\n", encoding="utf-8")
        (pkg / "b.py").write_text("import os\nfrom pkg.c import y\n", encoding="utf-8")
        (pkg / "c.py").write_text("def broken(:\n", encoding="utf-8")
        cache = pkg / "__pycache__"
        cache.mkdir()
        (cache / "ignored.py").write_text("import pkg.a\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_modules_imports_and_parse_errors(self) -> None:
        graph = build_import_graph(self.root)
        self.assertEqual(
            graph["modules"],
            {"pkg": "src/pkg/__init__.py", "pkg.a": "src/pkg/a.py", "pkg.b": "src/pkg/b.py"},
        )
        self.assertEqual(graph["parse_errors"], ["src/pkg/c.py"])
        self.assertEqual(graph["imports"], {"pkg": [], "pkg.a": ["pkg", "pkg.b"], "pkg.b": ["pkg"]})

    def test_cycle_between_modules_is_found(self) -> None:
        (self.root / "src" / "pkg" / "x.py").write_text("from pkg import y\n", encoding="utf-8")
        (self.root / "src" / "pkg" / "y.py").write_text("from pkg.x import f\n", encoding="utf-8")
        graph = build_import_graph(self.root)
        self.assertEqual(find_cycles(graph["imports"]), [["pkg.x", "pkg.y"]])

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_import_graph(self.root / "missing")

    def test_package_dir_escaping_root_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_import_graph(self.root, package_dir="../outside")

    def test_missing_package_dir_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_import_graph(self.root, package_dir="lib")


class TestModulesForChangedPaths(unittest.TestCase):
    def test_paths_are_normalized_and_unknown_ignored(self) -> None:
        modules = {"pkg.a": "src/pkg/a.py", "pkg.b": "src/pkg/b.py"}
        self.assertEqual(
            modules_for_changed_paths(modules, ["./src\\pkg\\b.py", "README.md", "src/pkg/a.py"]),
            ["pkg.a", "pkg.b"],
        )

    def test_empty_changes_give_empty_result(self) -> None:
        self.assertEqual(modules_for_changed_paths({"pkg.a": "src/pkg/a.py"}, []), [])

    def test_blank_and_non_text_entries_raise(self) -> None:
        with self.assertRaises(ValueError):
            modules_for_changed_paths({}, ["  "])
        with self.assertRaises(TypeError):
            modules_for_changed_paths({}, [3])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            modules_for_changed_paths({}, "src/pkg/a.py")


class TestPlanner(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        self.assertEqual(plan_waves(DIAMOND), [["d"], ["b", "c"], ["a"]])

    def test_diamond_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles(DIAMOND), [])

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])
        self.assertEqual(impacted_modules({}, []), [])

    def test_cycle_members_share_a_wave(self) -> None:
        graph = {"a": ["b"], "b": ["a", "c"], "c": []}
        self.assertEqual(find_cycles(graph), [["a", "b"]])
        self.assertEqual(plan_waves(graph), [["c"], ["a", "b"]])

    def test_self_loop_is_a_cycle(self) -> None:
        self.assertEqual(find_cycles({"x": ["x"], "y": []}), [["x"]])

    def test_multiple_cycles_are_sorted(self) -> None:
        graph = {"z1": ["z2"], "z2": ["z1"], "a1": ["a2"], "a2": ["a1"]}
        self.assertEqual(find_cycles(graph), [["a1", "a2"], ["z1", "z2"]])

    def test_targets_without_keys_become_nodes(self) -> None:
        self.assertEqual(normalize_graph({"a": ["ext"]}), {"a": frozenset({"ext"}), "ext": frozenset()})
        self.assertEqual(plan_waves({"a": ["ext"]}), [["ext"], ["a"]])

    def test_impacted_is_transitive_and_sorted(self) -> None:
        self.assertEqual(impacted_modules(DIAMOND, ["d"]), ["a", "b", "c", "d"])
        self.assertEqual(impacted_modules(DIAMOND, ["b"]), ["a", "b"])
        self.assertEqual(impacted_modules(DIAMOND, ["a"]), ["a"])

    def test_impact_with_no_changes_is_empty(self) -> None:
        self.assertEqual(impacted_modules(DIAMOND, []), [])

    def test_impact_of_unknown_module_raises(self) -> None:
        with self.assertRaises(ValueError):
            impacted_modules(DIAMOND, ["nope"])

    def test_blank_and_non_text_names_raise(self) -> None:
        with self.assertRaises(ValueError):
            normalize_graph({" ": []})
        with self.assertRaises(TypeError):
            normalize_graph({"a": [1]})  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            normalize_graph({"a": "bc"})
        with self.assertRaises(TypeError):
            impacted_modules(DIAMOND, "d")

    def test_summary_fields(self) -> None:
        graph = {"a": ["b", "c"], "b": ["a"], "c": ["c"], "d": []}
        summary = summarize_graph(graph, ["b"])
        self.assertEqual(summary["node_count"], 4)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [["a", "b"], ["c"]])
        self.assertEqual(summary["waves"], [["c", "d"], ["a", "b"]])
        self.assertEqual(summary["impacted_modules"], ["a", "b"])

    def test_summary_without_changes(self) -> None:
        summary = summarize_graph(DIAMOND)
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["edge_count"], 4)

    def test_json_is_sorted_and_round_trips(self) -> None:
        summary = summarize_graph(DIAMOND, ["d"])
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(list(json.loads(text)), sorted(summary))

    def test_json_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            summary_to_json(["not", "a", "mapping"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
