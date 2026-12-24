import ast
import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_c00 import (
    build_dependency_graph,
    imported_names,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_c00 import (
    find_cycles,
    impacted_modules,
    impacted_waves,
    plan_waves,
    strongly_connected_components,
    summarize,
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
    def test_paths_map_to_dotted_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for_path("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("pkg\\mod.py"), "pkg.mod")

    def test_invalid_paths_are_rejected(self) -> None:
        self.assertIsNone(module_name_for_path("pkg/readme.txt"))
        self.assertIsNone(module_name_for_path("my-pkg/mod.py"))
        self.assertIsNone(module_name_for_path("__init__.py"))


class TestImportedNames(unittest.TestCase):
    def names(self, source: str, module: str, is_package: bool = False) -> list[str]:
        return imported_names(ast.parse(textwrap.dedent(source)), module, is_package=is_package)

    def test_relative_imports_resolve_against_package(self) -> None:
        source = """\
            from . import sibling
            from .. import top
            from ..other import thing
            """
        self.assertEqual(
            self.names(source, "pkg.sub.mod"),
            ["pkg", "pkg.other", "pkg.other.thing", "pkg.sub", "pkg.sub.sibling", "pkg.top"],
        )

    def test_relative_import_in_package_init(self) -> None:
        self.assertEqual(self.names("from .core import x\n", "pkg", True), ["pkg.core", "pkg.core.x"])

    def test_relative_import_beyond_top_level_is_ignored(self) -> None:
        self.assertEqual(self.names("from ... import x\n", "pkg.mod"), [])

    def test_absolute_and_nested_imports(self) -> None:
        source = """\
            import os.path
            def f():
                from pkg import util
            """
        self.assertEqual(self.names(source, "pkg.mod"), ["os.path", "pkg", "pkg.util"])


class TestBuildDependencyGraph(RepoTestCase):
    def test_diamond_graph(self) -> None:
        self.write("app/__init__.py")
        self.write("app/base.py", "import json\n")
        self.write("app/left.py", "from app import base\n")
        self.write("app/right.py", "from .base import VALUE\n")
        self.write("app/top.py", "from . import left, right\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(
            graph.edges,
            {
                "app": (),
                "app.base": (),
                "app.left": ("app", "app.base"),
                "app.right": ("app.base",),
                "app.top": ("app", "app.left", "app.right"),
            },
        )
        self.assertEqual(graph.modules["app.top"], "app/top.py")
        self.assertEqual(graph.edge_count, 6)
        self.assertEqual(graph.parse_errors, ())

    def test_syntax_error_is_reported_and_kept_as_leaf(self) -> None:
        self.write("pkg/__init__.py")
        self.write("pkg/broken.py", "def oops(:\n")
        self.write("pkg/user.py", "from . import broken\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(graph.parse_errors, ("pkg/broken.py",))
        self.assertEqual(graph.edges["pkg.broken"], ())
        self.assertEqual(graph.edges["pkg.user"], ("pkg", "pkg.broken"))

    def test_skips_hidden_and_cache_directories_and_self_imports(self) -> None:
        self.write("mod.py", "import mod\n")
        self.write(".hidden/x.py", "import mod\n")
        self.write("__pycache__/y.py", "import mod\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(graph.edges, {"mod": ()})

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_dependency_graph(self.root / "missing")


class TestCyclesAndWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        edges = {"top": ["right", "left"], "left": ["base"], "right": ["base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["left", "right"], ["top"]])
        self.assertEqual(find_cycles(edges), [])

    def test_waves_include_nodes_only_seen_as_targets(self) -> None:
        self.assertEqual(plan_waves({"b": ["a"], "c": ["a"]}), [["a"], ["b", "c"]])

    def test_cycles_are_canonical_and_sorted(self) -> None:
        edges = {"z": ["y"], "y": ["z"], "c": ["a"], "a": ["b"], "b": ["c"], "s": ["s"], "d": ["a"]}
        self.assertEqual(find_cycles(edges), [["a", "b", "c"], ["s"], ["y", "z"]])
        self.assertEqual(
            strongly_connected_components(edges),
            [["a", "b", "c"], ["d"], ["s"], ["y", "z"]],
        )

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"app": ["a"], "a": ["b"], "b": ["a", "base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["a", "b"], ["app"]])

    def test_results_do_not_depend_on_insertion_order(self) -> None:
        edges = {"d": ["b", "c"], "b": ["a"], "c": ["a"], "a": ["c"]}
        reordered = {key: list(reversed(edges[key])) for key in reversed(list(edges))}
        self.assertEqual(plan_waves(edges), plan_waves(reordered))
        self.assertEqual(find_cycles(edges), find_cycles(reordered))

    def test_long_chain_does_not_recurse(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        self.assertEqual(len(plan_waves(edges)), 5001)
        self.assertEqual(find_cycles(edges), [])


class TestImpact(RepoTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("pkg/__init__.py")
        self.write("pkg/base.py")
        self.write("pkg/mid.py", "from . import base\n")
        self.write("pkg/leaf.py", "from .mid import thing\n")
        self.write("pkg/other.py", "import json\n")
        self.graph = build_dependency_graph(self.root)

    def test_transitive_impact(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["pkg/base.py"]),
            ["pkg.base", "pkg.leaf", "pkg.mid"],
        )
        self.assertEqual(
            impacted_waves(self.graph, ["pkg/base.py"]),
            [["pkg.base"], ["pkg.mid"], ["pkg.leaf"]],
        )

    def test_impact_of_leaf_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["./pkg/leaf.py"]), ["pkg.leaf"])

    def test_unknown_and_non_python_paths_are_ignored(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["README.md", "pkg/gone.py"]), [])

    def test_impact_through_cycle(self) -> None:
        self.write("pkg/base.py", "from . import leaf\n")
        graph = build_dependency_graph(self.root)
        self.assertEqual(
            impacted_modules(graph, ["pkg/mid.py"]),
            ["pkg.base", "pkg.leaf", "pkg.mid"],
        )
        self.assertEqual(
            impacted_waves(graph, ["pkg/mid.py"]),
            [["pkg.base", "pkg.leaf", "pkg.mid"]],
        )


class TestSummary(RepoTestCase):
    def test_summary_and_json(self) -> None:
        self.write("pkg/__init__.py")
        self.write("pkg/a.py", "from . import b\n")
        self.write("pkg/b.py", "from . import a\n")
        self.write("pkg/c.py", "import pkg.a\n")
        self.write("pkg/bad.py", "class :\n")
        graph = build_dependency_graph(self.root)

        summary = summarize(graph, ["pkg/c.py"])

        self.assertEqual(
            summary,
            {
                "node_count": 5,
                "edge_count": 5,
                "cycles": [["pkg.a", "pkg.b"]],
                "waves": [["pkg", "pkg.bad"], ["pkg.a", "pkg.b"], ["pkg.c"]],
                "impacted_modules": ["pkg.c"],
                "impacted_waves": [["pkg.c"]],
                "parse_errors": ["pkg/bad.py"],
            },
        )
        text = summary_to_json(summary)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(summarize(build_dependency_graph(self.root), ["pkg/c.py"])))

    def test_summary_without_changes(self) -> None:
        self.write("solo.py")
        summary = summarize(build_dependency_graph(self.root))
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["waves"], [["solo"]])


if __name__ == "__main__":
    unittest.main()
