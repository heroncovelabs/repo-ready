import json
import unittest

from repo_ready.dep_graph_ast_l23_c00 import (
    ImportParseError,
    build_import_graph,
    module_name_from_path,
    parse_imports,
)
from repo_ready.dep_graph_planner_l23_c00 import (
    changed_modules_from_paths,
    execution_waves,
    find_cycles,
    impacted_modules,
    plan,
    summary_to_json,
)


def _graph(edges):
    nodes = sorted(set(edges) | {d for deps in edges.values() for d in deps})
    return {"nodes": nodes, "edges": {n: list(edges.get(n, [])) for n in nodes}}


DIAMOND = _graph({"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []})


class TestModuleNames(unittest.TestCase):
    def test_plain_module_and_package(self):
        self.assertEqual(module_name_from_path("pkg/sub/mod.py"), ("pkg.sub.mod", False))
        self.assertEqual(module_name_from_path("pkg/__init__.py"), ("pkg", True))

    def test_invalid_paths_rejected(self):
        for bad in ["", "   ", "a.txt", "/abs/x.py", "../x.py", "a/../b.py", "__init__.py", "a\\b.py"]:
            with self.subTest(path=bad):
                with self.assertRaises(ValueError):
                    module_name_from_path(bad)
        with self.assertRaises(TypeError):
            module_name_from_path(None)


class TestParseImports(unittest.TestCase):
    def test_absolute_and_relative_imports(self):
        src = "import a.b\nfrom . import c\nfrom .x import y\nimport os\n"
        self.assertEqual(
            parse_imports(src, "pkg.m"),
            ["a", "a.b", "os", "pkg", "pkg.c", "pkg.x", "pkg.x.y"],
        )

    def test_package_init_relative_base_is_itself(self):
        self.assertEqual(parse_imports("from . import c\n", "pkg", True), ["pkg", "pkg.c"])

    def test_star_import_contributes_base_only(self):
        self.assertEqual(parse_imports("from pkg.x import *\n", "m"), ["pkg.x"])

    def test_syntax_error_raises(self):
        with self.assertRaises(ImportParseError):
            parse_imports("def broken(:\n", "m")
        self.assertTrue(issubclass(ImportParseError, ValueError))

    def test_relative_import_above_top_level_raises(self):
        with self.assertRaises(ImportParseError):
            parse_imports("from .. import x\n", "m")

    def test_empty_source_has_no_imports(self):
        self.assertEqual(parse_imports("", "m"), [])


class TestBuildGraph(unittest.TestCase):
    def test_relative_imports_become_edges(self):
        g = build_import_graph({
            "pkg/__init__.py": "",
            "pkg/a.py": "from .b import f\n",
            "pkg/b.py": "import json\n",
        })
        self.assertEqual(g["nodes"], ["pkg", "pkg.a", "pkg.b"])
        self.assertEqual(g["edges"]["pkg.a"], ["pkg.b"])
        self.assertEqual(g["edges"]["pkg.b"], [])
        self.assertEqual(g["syntax_errors"], {})

    def test_syntax_error_keeps_node_without_edges(self):
        g = build_import_graph({"bad.py": "def(:\n", "ok.py": "import bad\n"})
        self.assertIn("bad", g["nodes"])
        self.assertEqual(g["edges"]["bad"], [])
        self.assertEqual(g["edges"]["ok"], ["bad"])
        self.assertIn("bad.py", g["syntax_errors"])

    def test_duplicate_module_rejected(self):
        with self.assertRaises(ValueError):
            build_import_graph({"a.py": "", "a/__init__.py": ""})

    def test_non_mapping_rejected(self):
        with self.assertRaises(TypeError):
            build_import_graph(["a.py"])


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self):
        self.assertEqual(execution_waves(DIAMOND), [["d"], ["b", "c"], ["a"]])

    def test_independent_modules_share_wave_zero(self):
        self.assertEqual(execution_waves(_graph({"z": [], "m": [], "a": []})), [["a", "m", "z"]])

    def test_empty_graph(self):
        self.assertEqual(execution_waves({"nodes": [], "edges": {}}), [])

    def test_cycle_grouped_as_one_unit(self):
        g = _graph({"a": ["b"], "b": ["a"], "c": ["a"]})
        self.assertEqual(execution_waves(g), [["a", "b"], ["c"]])

    def test_unknown_edge_target_rejected(self):
        with self.assertRaises(ValueError):
            execution_waves({"nodes": ["a"], "edges": {"a": ["zz"]}})


class TestCycles(unittest.TestCase):
    def test_no_cycles_in_diamond(self):
        self.assertEqual(find_cycles(DIAMOND), [])

    def test_two_module_cycle_with_tail(self):
        g = _graph({"a": ["b"], "b": ["a"], "c": ["a"]})
        self.assertEqual(find_cycles(g), [["a", "b"]])

    def test_self_import_is_cycle(self):
        self.assertEqual(find_cycles(_graph({"x": ["x"], "y": []})), [["x"]])

    def test_multiple_components_sorted(self):
        g = _graph({"p": ["q"], "q": ["p"], "a": ["b"], "b": ["c"], "c": ["a"]})
        self.assertEqual(find_cycles(g), [["a", "b", "c"], ["p", "q"]])

    def test_empty_graph_has_no_cycles(self):
        self.assertEqual(find_cycles({"nodes": [], "edges": {}}), [])


class TestImpact(unittest.TestCase):
    def test_transitive_impact_on_leaf(self):
        self.assertEqual(impacted_modules(DIAMOND, ["d"]), ["a", "b", "c", "d"])

    def test_impact_on_middle_module(self):
        self.assertEqual(impacted_modules(DIAMOND, ["b"]), ["a", "b"])

    def test_impact_on_root_is_only_root(self):
        self.assertEqual(impacted_modules(DIAMOND, ["a"]), ["a"])

    def test_no_changes_no_impact(self):
        self.assertEqual(impacted_modules(DIAMOND, []), [])

    def test_unknown_changed_module_rejected(self):
        with self.assertRaises(ValueError):
            impacted_modules(DIAMOND, ["nope"])

    def test_changed_paths_to_modules(self):
        self.assertEqual(
            changed_modules_from_paths(["pkg/b.py", "pkg/__init__.py", "pkg/b.py"]),
            ["pkg", "pkg.b"],
        )
        with self.assertRaises(TypeError):
            changed_modules_from_paths("pkg/b.py")


class TestPlanSummary(unittest.TestCase):
    def setUp(self):
        self.sources = {
            "app/__init__.py": "",
            "app/core.py": "from . import util\n",
            "app/util.py": "from .core import run\n",
            "app/main.py": "from app import core\n",
            "app/broken.py": "class(\n",
        }

    def test_summary_fields(self):
        s = plan(self.sources, ["app/util.py"])
        self.assertEqual(s["node_count"], 5)
        self.assertEqual(s["edge_count"], 5)
        self.assertEqual(s["cycles"], [["app.core", "app.util"]])
        self.assertEqual(
            s["waves"],
            [["app", "app.broken"], ["app.core", "app.util"], ["app.main"]],
        )
        self.assertEqual(s["impacted_modules"], ["app.core", "app.main", "app.util"])
        self.assertIn("app/broken.py", s["syntax_errors"])

    def test_no_changes_gives_empty_impact(self):
        self.assertEqual(plan(self.sources)["impacted_modules"], [])

    def test_empty_repository(self):
        s = plan({})
        self.assertEqual(s["node_count"], 0)
        self.assertEqual(s["edge_count"], 0)
        self.assertEqual(s["waves"], [])
        self.assertEqual(s["cycles"], [])

    def test_json_round_trip(self):
        s = plan(self.sources, ["app/util.py"])
        text = summary_to_json(s)
        data = json.loads(text)
        self.assertEqual(data["edge_count"], 5)
        self.assertEqual(data["waves"], s["waves"])
        self.assertEqual(text, summary_to_json(s))

    def test_json_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            summary_to_json(["x"])


if __name__ == "__main__":
    unittest.main()
