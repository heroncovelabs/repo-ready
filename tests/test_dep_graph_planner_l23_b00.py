import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_b00 import (
    build_import_graph,
    extract_imports,
    module_name_for_path,
    resolve_relative,
    scan_repository,
)
from repo_ready.dep_graph_planner_l23_b00 import (
    build_summary,
    find_cycles,
    impacted_modules,
    plan_waves,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/top.py": "from app import left\nfrom app.right import thing\n",
    "app/left.py": "from . import base\n",
    "app/right.py": "from .base import helper\n",
    "app/base.py": "import os\nimport json\n",
}


class TestModuleNames(unittest.TestCase):
    def test_paths_map_to_dotted_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/mod.py"), ("pkg.mod", False))
        self.assertEqual(module_name_for_path("./pkg/sub/__init__.py"), ("pkg.sub", True))
        self.assertEqual(module_name_for_path("pkg\\mod.py"), ("pkg.mod", False))

    def test_non_python_or_invalid_paths_are_rejected(self) -> None:
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("my-pkg/mod.py"))
        self.assertIsNone(module_name_for_path("__init__.py"))


class TestRelativeImports(unittest.TestCase):
    def test_resolve_relative(self) -> None:
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 1, "other"), "pkg.sub.other")
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 2, "util"), "pkg.util")
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 1, None), "pkg.sub")
        self.assertEqual(resolve_relative("pkg.sub", True, 1, "mod"), "pkg.sub.mod")
        self.assertEqual(resolve_relative("pkg.mod", False, 0, "os"), "os")

    def test_relative_import_beyond_top_level_is_unresolved(self) -> None:
        self.assertIsNone(resolve_relative("pkg.mod", False, 2, "x"))
        self.assertIsNone(resolve_relative("script", False, 1, None))

    def test_extract_imports_resolves_relative_names(self) -> None:
        source = "from . import a, b\nfrom ..core import *\nimport os.path\n"
        self.assertEqual(
            extract_imports(source, "pkg.sub.mod"),
            ["os.path", "pkg.core", "pkg.sub", "pkg.sub.a", "pkg.sub.b"],
        )

    def test_graph_resolves_relative_and_package_local_imports(self) -> None:
        graph = build_import_graph(
            {
                "pkg/__init__.py": "from .api import run\n",
                "pkg/api.py": "from .sub import worker\nimport requests\n",
                "pkg/sub/__init__.py": "",
                "pkg/sub/worker.py": "from ..util import tool\nimport pkg.sub.missing\n",
                "pkg/util.py": "from __future__ import annotations\n",
            }
        )
        self.assertEqual(
            graph.edges,
            (
                ("pkg", "pkg.api"),
                ("pkg.api", "pkg.sub"),
                ("pkg.api", "pkg.sub.worker"),
                ("pkg.sub.worker", "pkg.sub"),
                ("pkg.sub.worker", "pkg.util"),
            ),
        )
        self.assertEqual(graph.errors, {})


class TestDiamond(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_import_graph(DIAMOND)

    def test_edges(self) -> None:
        self.assertEqual(
            self.graph.edges,
            (
                ("app.left", "app"),
                ("app.left", "app.base"),
                ("app.right", "app.base"),
                ("app.top", "app"),
                ("app.top", "app.left"),
                ("app.top", "app.right"),
            ),
        )

    def test_waves_put_dependencies_first(self) -> None:
        self.assertEqual(
            plan_waves(self.graph.nodes, self.graph.edges),
            [["app", "app.base"], ["app.left", "app.right"], ["app.top"]],
        )
        self.assertEqual(find_cycles(self.graph.nodes, self.graph.edges), [])

    def test_waves_ignore_input_order(self) -> None:
        reordered = list(reversed(self.graph.edges))
        self.assertEqual(
            plan_waves(reversed(self.graph.nodes), reordered),
            plan_waves(self.graph.nodes, self.graph.edges),
        )

    def test_impact_is_transitive(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["app/base.py"]),
            ["app.base", "app.left", "app.right", "app.top"],
        )
        self.assertEqual(impacted_modules(self.graph, ["./app/left.py"]), ["app.left", "app.top"])
        self.assertEqual(impacted_modules(self.graph, ["app/top.py"]), ["app.top"])

    def test_impact_ignores_unknown_paths(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["docs/index.md", "other/x.py"]), [])
        self.assertEqual(impacted_modules(self.graph, []), [])


class TestSyntaxErrors(unittest.TestCase):
    def test_broken_file_is_a_node_without_edges(self) -> None:
        graph = build_import_graph({"a.py": "import b\n", "b.py": "def broken(:\n    import a\n"})
        self.assertEqual(graph.nodes, ["a", "b"])
        self.assertEqual(graph.edges, (("a", "b"),))
        self.assertEqual(list(graph.errors), ["b.py"])
        self.assertIn("line 1", graph.errors["b.py"])

    def test_extract_imports_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            extract_imports("import (", "mod")

    def test_summary_lists_syntax_errors(self) -> None:
        summary = build_summary(build_import_graph({"bad.py": "x = = 1\n"}))
        self.assertEqual([entry["path"] for entry in summary["syntax_errors"]], ["bad.py"])
        self.assertEqual(summary["waves"], [["bad"]])


class TestCycles(unittest.TestCase):
    def test_cycles_are_canonical(self) -> None:
        edges = [("c", "b"), ("b", "c"), ("z", "y"), ("y", "x"), ("x", "z"), ("self", "self"), ("a", "b")]
        expected = [["b", "c"], ["self"], ["x", "y", "z"]]
        self.assertEqual(find_cycles([], edges), expected)
        self.assertEqual(find_cycles([], list(reversed(edges))), expected)

    def test_acyclic_graph_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles(["lonely"], [("a", "b"), ("b", "c")]), [])

    def test_cycle_members_share_a_wave(self) -> None:
        graph = build_import_graph(
            {
                "core.py": "",
                "a.py": "import b\nimport core\n",
                "b.py": "import a\n",
                "cli.py": "import a\n",
            }
        )
        self.assertEqual(find_cycles(graph.nodes, graph.edges), [["a", "b"]])
        self.assertEqual(plan_waves(graph.nodes, graph.edges), [["core"], ["a", "b"], ["cli"]])
        self.assertEqual(impacted_modules(graph, ["b.py"]), ["a", "b", "cli"])

    def test_waves_cover_every_node_once(self) -> None:
        edges = [(f"m{i}", f"m{i + 1}") for i in range(2000)] + [("m2000", "m1000")]
        waves = plan_waves([], edges)
        flattened = [node for wave in waves for node in wave]
        self.assertEqual(sorted(flattened), sorted({node for edge in edges for node in edge}))
        self.assertEqual(len(find_cycles([], edges)), 1)


class TestSummary(unittest.TestCase):
    def test_summary_and_json(self) -> None:
        graph = build_import_graph(DIAMOND)
        summary = build_summary(graph, ["app/right.py"])
        self.assertEqual(summary["node_count"], 5)
        self.assertEqual(summary["edge_count"], 6)
        self.assertEqual(summary["cycles"], [])
        self.assertEqual(summary["waves"], [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])
        self.assertEqual(summary["impacted_modules"], ["app.right", "app.top"])
        text = summary_to_json(summary)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(build_summary(build_import_graph(DIAMOND), ["app/right.py"])))

    def test_empty_graph(self) -> None:
        summary = build_summary(build_import_graph({}))
        self.assertEqual(
            summary,
            {
                "node_count": 0,
                "edge_count": 0,
                "cycles": [],
                "waves": [],
                "impacted_modules": [],
                "syntax_errors": [],
            },
        )


class TestScanRepository(unittest.TestCase):
    def test_scans_files_and_skips_hidden_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, source in DIAMOND.items():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(source, encoding="utf-8")
            (root / ".venv").mkdir()
            (root / ".venv" / "hidden.py").write_text("import app\n", encoding="utf-8")
            (root / "notes.txt").write_text("import app\n", encoding="utf-8")
            graph = scan_repository(root)
        self.assertEqual(graph, build_import_graph(DIAMOND))


if __name__ == "__main__":
    unittest.main()
