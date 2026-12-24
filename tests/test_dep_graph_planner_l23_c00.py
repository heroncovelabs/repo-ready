import json
import unittest

from repo_ready.dep_graph_ast_l23_c00 import (
    build_import_graph,
    extract_import_candidates,
    module_name_for_path,
    resolve_candidate,
)
from repo_ready.dep_graph_planner_l23_c00 import (
    changed_modules,
    execution_waves,
    find_cycles,
    impacted_modules,
    strongly_connected_components,
    summarize,
    to_json,
)


DIAMOND = {
    "a.py": "import b\nimport c\n",
    "b.py": "import d\n",
    "c.py": "import d\n",
    "d.py": "",
}


class TestModuleNameForPath(unittest.TestCase):
    def test_plain_and_package_paths(self):
        self.assertEqual(module_name_for_path("pkg/a.py"), ("pkg.a", False))
        self.assertEqual(module_name_for_path("pkg/__init__.py"), ("pkg", True))
        self.assertEqual(module_name_for_path("top.py"), ("top", False))

    def test_backslashes_are_separators(self):
        self.assertEqual(module_name_for_path("pkg\\sub\\m.py"), ("pkg.sub.m", False))

    def test_rejects_malformed_paths(self):
        for bad in ["", "/abs.py", "a/../b.py", "a//b.py", "a.txt", "1bad.py", "my-mod.py", "__init__.py"]:
            with self.subTest(path=bad):
                with self.assertRaises(ValueError):
                    module_name_for_path(bad)

    def test_rejects_non_string(self):
        with self.assertRaises(ValueError):
            module_name_for_path(None)


class TestExtractImports(unittest.TestCase):
    def test_absolute_imports(self):
        src = "import os.path\nfrom json import loads\nfrom x.y import *\n"
        self.assertEqual(extract_import_candidates(src, "m"), ["json", "json.loads", "os.path", "x.y"])

    def test_relative_import_from_module(self):
        src = "from . import x\nfrom .b import c\n"
        self.assertEqual(extract_import_candidates(src, "pkg.a"), ["pkg", "pkg.b", "pkg.b.c", "pkg.x"])

    def test_relative_import_from_package_init(self):
        src = "from . import x\n"
        self.assertEqual(extract_import_candidates(src, "pkg", is_package=True), ["pkg", "pkg.x"])

    def test_double_dot_goes_up_one_package(self):
        src = "from .. import y\n"
        self.assertEqual(extract_import_candidates(src, "pkg.sub.a"), ["pkg", "pkg.y"])

    def test_relative_import_escaping_top_level_is_skipped(self):
        src = "from ... import z\n"
        self.assertEqual(extract_import_candidates(src, "pkg.a"), [])

    def test_syntax_error_raises(self):
        with self.assertRaises(SyntaxError):
            extract_import_candidates("def (:\n", "m")

    def test_empty_module_name_raises(self):
        with self.assertRaises(ValueError):
            extract_import_candidates("", "")

    def test_resolve_longest_known_prefix(self):
        known = {"pkg", "pkg.a"}
        self.assertEqual(resolve_candidate("pkg.a.thing", known), "pkg.a")
        self.assertEqual(resolve_candidate("pkg.zz", known), "pkg")
        self.assertIsNone(resolve_candidate("other", known))


class TestBuildImportGraph(unittest.TestCase):
    def test_diamond_graph(self):
        graph = build_import_graph(DIAMOND)
        self.assertEqual(graph["modules"], {"a": "a.py", "b": "b.py", "c": "c.py", "d": "d.py"})
        self.assertEqual(graph["imports"], {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []})
        self.assertEqual(graph["parse_errors"], [])

    def test_relative_imports_resolve_to_internal_modules(self):
        graph = build_import_graph(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": "from . import b\n",
                "pkg/b.py": "from .a import thing\n",
            }
        )
        self.assertEqual(graph["imports"]["pkg.a"], ["pkg", "pkg.b"])
        self.assertEqual(graph["imports"]["pkg.b"], ["pkg.a"])
        self.assertEqual(graph["imports"]["pkg"], [])

    def test_external_and_self_imports_ignored(self):
        graph = build_import_graph({"a.py": "import os\nimport a\n", "b.py": "import a\n"})
        self.assertEqual(graph["imports"], {"a": [], "b": ["a"]})

    def test_syntax_error_reported_without_edges(self):
        graph = build_import_graph({"ok.py": "import bad\n", "bad.py": "def (:\n"})
        self.assertEqual(graph["parse_errors"], ["bad.py"])
        self.assertEqual(graph["imports"], {"bad": [], "ok": ["bad"]})

    def test_rejects_malformed_input(self):
        with self.assertRaises(TypeError):
            build_import_graph(["a.py"])
        with self.assertRaises(ValueError):
            build_import_graph({"../x.py": ""})


class TestPlanner(unittest.TestCase):
    def test_scc_is_canonical(self):
        imports = {"a": ["b"], "b": ["a"], "c": []}
        self.assertEqual(strongly_connected_components(imports), [["a", "b"], ["c"]])

    def test_find_cycles_only_multi_module_components(self):
        imports = {"x": ["y"], "y": ["x"], "z": ["x"], "w": []}
        self.assertEqual(find_cycles(imports), [["x", "y"]])

    def test_no_cycles_in_diamond(self):
        self.assertEqual(find_cycles({"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}), [])

    def test_diamond_waves(self):
        imports = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}
        self.assertEqual(execution_waves(imports), [["d"], ["b", "c"], ["a"]])

    def test_cycle_shares_a_wave(self):
        imports = {"x": ["y"], "y": ["x"], "z": ["x"]}
        self.assertEqual(execution_waves(imports), [["x", "y"], ["z"]])

    def test_independent_modules_form_one_sorted_wave(self):
        self.assertEqual(execution_waves({"q": [], "b": [], "m": []}), [["b", "m", "q"]])

    def test_empty_graph(self):
        self.assertEqual(execution_waves({}), [])
        self.assertEqual(find_cycles({}), [])

    def test_unknown_dependency_rejected(self):
        with self.assertRaises(ValueError):
            execution_waves({"a": ["zz"]})

    def test_self_dependency_rejected(self):
        with self.assertRaises(ValueError):
            strongly_connected_components({"a": ["a"]})

    def test_deep_chain_does_not_hit_recursion_limit(self):
        imports = {f"m{i}": [f"m{i + 1}"] for i in range(3000)}
        imports["m3000"] = []
        self.assertEqual(len(execution_waves(imports)), 3001)

    def test_changed_modules_from_paths(self):
        modules = {"a": "a.py", "b": "pkg/b.py"}
        self.assertEqual(changed_modules(modules, ["./pkg\\b.py", "unknown.md"]), ["b"])
        self.assertEqual(changed_modules(modules, []), [])

    def test_changed_modules_rejects_empty_path(self):
        with self.assertRaises(ValueError):
            changed_modules({"a": "a.py"}, [""])

    def test_transitive_impact_on_diamond(self):
        imports = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}
        self.assertEqual(impacted_modules(imports, ["d"]), ["a", "b", "c", "d"])
        self.assertEqual(impacted_modules(imports, ["b"]), ["a", "b"])
        self.assertEqual(impacted_modules(imports, ["a"]), ["a"])
        self.assertEqual(impacted_modules(imports, []), [])

    def test_impact_unknown_module_rejected(self):
        with self.assertRaises(ValueError):
            impacted_modules({"a": []}, ["nope"])


class TestSummary(unittest.TestCase):
    def test_summary_fields_for_diamond(self):
        graph = build_import_graph(DIAMOND)
        summary = summarize(graph, ["b.py"])
        self.assertEqual(summary["node_count"], 4)
        self.assertEqual(summary["edge_count"], 4)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["d"], ["b", "c"], ["a"]])
        self.assertEqual(summary["changed_modules"], ["b"])
        self.assertEqual(summary["impacted_modules"], ["a", "b"])
        self.assertEqual(summary["parse_errors"], [])

    def test_summary_without_changes_has_no_impact(self):
        summary = summarize(build_import_graph(DIAMOND))
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["changed_modules"], [])

    def test_summary_reports_cycles_and_parse_errors(self):
        graph = build_import_graph({"x.py": "import y\n", "y.py": "import x\n", "bad.py": "(\n"})
        summary = summarize(graph, ["x.py"])
        self.assertEqual(summary["cycles"], [["x", "y"]])
        self.assertEqual(summary["edge_count"], 2)
        self.assertEqual(summary["waves"], [["bad", "x", "y"]])
        self.assertEqual(summary["impacted_modules"], ["x", "y"])
        self.assertEqual(summary["parse_errors"], ["bad.py"])

    def test_summary_rejects_bad_graph(self):
        with self.assertRaises(ValueError):
            summarize({"imports": {}})

    def test_to_json_round_trip(self):
        summary = summarize(build_import_graph(DIAMOND), ["d.py"])
        text = to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, to_json(summary))
        self.assertIn('"node_count": 4', text)

    def test_to_json_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            to_json([1, 2])


if __name__ == "__main__":
    unittest.main()
