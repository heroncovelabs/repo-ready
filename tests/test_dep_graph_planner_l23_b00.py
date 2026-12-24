import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_b00 import (
    DependencyGraph,
    build_dependency_graph,
    extract_dependencies,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_b00 import (
    find_cycles,
    impacted_modules,
    plan_waves,
    summarize,
    to_json,
)


class TreeTestCase(unittest.TestCase):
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
        self.assertEqual(module_name_for_path("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for_path("pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for_path("pkg\\mod.py"), "pkg.mod")
        self.assertIsNone(module_name_for_path("README.md"))
        self.assertIsNone(module_name_for_path("__init__.py"))
        self.assertIsNone(module_name_for_path("../outside.py"))


class TestExtraction(unittest.TestCase):
    KNOWN = {"pkg", "pkg.a", "pkg.b", "pkg.sub", "pkg.sub.c"}

    def deps(self, source: str, module: str, is_package: bool = False) -> set[str]:
        return extract_dependencies(
            textwrap.dedent(source), module, is_package=is_package, known_modules=self.KNOWN
        )

    def test_relative_imports(self) -> None:
        source = """\
            from . import a
            from .b import thing
            from .. import b as parent_b
            """
        self.assertEqual(self.deps(source, "pkg.sub.c"), {"pkg.sub", "pkg.b"})
        self.assertEqual(self.deps("from . import a, b\n", "pkg.sub.c"), {"pkg.sub"})
        self.assertEqual(self.deps("from .a import x\nfrom . import b\n", "pkg.b"), {"pkg.a"})

    def test_relative_imports_from_package_init(self) -> None:
        self.assertEqual(self.deps("from . import a\nfrom .sub import c\n", "pkg", is_package=True), {"pkg.a", "pkg.sub.c"})
        self.assertEqual(self.deps("from .c import *\n", "pkg.sub", is_package=True), {"pkg.sub.c"})

    def test_relative_import_beyond_top_level_is_ignored(self) -> None:
        self.assertEqual(self.deps("from ... import a\n", "pkg.a"), set())
        self.assertEqual(self.deps("from . import pkg\n", "toplevel"), set())

    def test_package_local_absolute_imports_resolve_to_longest_module(self) -> None:
        source = """\
            import os
            import pkg.sub.c.attr
            from pkg import a, missing
            from pkg.b import name

            def later():
                import pkg.sub
            """
        self.assertEqual(self.deps(source, "pkg.a"), {"pkg.sub.c", "pkg", "pkg.b", "pkg.sub"})

    def test_self_import_is_ignored(self) -> None:
        self.assertEqual(self.deps("import pkg.a\n", "pkg.a"), set())

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            self.deps("def broken(:\n", "pkg.a")


class TestBuildGraph(TreeTestCase):
    def test_tree_with_relative_imports_and_syntax_error(self) -> None:
        self.write("pkg/__init__.py", "from .core import Engine\n")
        self.write("pkg/core.py", "from . import util\nimport json\n")
        self.write("pkg/util.py", "")
        self.write("pkg/broken.py", "import pkg.util\ndef oops(:\n")
        self.write("pkg/__pycache__/cached.py", "import pkg\n")
        self.write(".hidden/secret.py", "import pkg\n")
        self.write("notes.txt", "import pkg\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(
            graph.modules,
            {
                "pkg": "pkg/__init__.py",
                "pkg.broken": "pkg/broken.py",
                "pkg.core": "pkg/core.py",
                "pkg.util": "pkg/util.py",
            },
        )
        self.assertEqual(
            graph.edges,
            {"pkg": ("pkg.core",), "pkg.broken": (), "pkg.core": ("pkg.util",), "pkg.util": ()},
        )
        self.assertEqual(graph.syntax_errors, ("pkg/broken.py",))

    def test_undecodable_file_is_reported(self) -> None:
        (self.root / "bad.py").write_bytes(b"\xff\xfe\x00import x\n")
        graph = build_dependency_graph(self.root)
        self.assertEqual(graph.syntax_errors, ("bad.py",))
        self.assertEqual(graph.edges, {"bad": ()})

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_dependency_graph(self.root / "nope")


class TestCycles(unittest.TestCase):
    def test_no_cycles_in_dag(self) -> None:
        self.assertEqual(find_cycles({"a": ["b"], "b": []}), [])

    def test_cycles_are_canonical_and_sorted(self) -> None:
        edges = {"z": ["y"], "y": ["x"], "x": ["z"], "c": ["b"], "b": ["c", "a"], "a": [], "s": ["s"]}
        self.assertEqual(find_cycles(edges), [["b", "c"], ["s"], ["x", "y", "z"]])

    def test_cycles_independent_of_insertion_order(self) -> None:
        first = {"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c", "a"]}
        second = dict(reversed(list(first.items())))
        self.assertEqual(find_cycles(first), find_cycles(second))
        self.assertEqual(find_cycles(first), [["a", "b"], ["c", "d"]])

    def test_deep_chain_does_not_hit_recursion_limit(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        edges["m05000"] = ["m00000"]
        self.assertEqual(len(find_cycles(edges)[0]), 5001)


class TestWaves(unittest.TestCase):
    def test_diamond(self) -> None:
        edges = {"top": ["left", "right"], "left": ["base"], "right": ["base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["left", "right"], ["top"]])

    def test_targets_without_entries_are_nodes(self) -> None:
        self.assertEqual(plan_waves({"a": ["b"]}), [["b"], ["a"]])

    def test_waves_sorted_lexicographically(self) -> None:
        edges = {"zeta": [], "alpha": [], "mid": [], "beta": ["zeta"]}
        self.assertEqual(plan_waves(edges), [["alpha", "mid", "zeta"], ["beta"]])

    def test_cycle_scheduled_as_single_wave(self) -> None:
        edges = {"app": ["a"], "a": ["b"], "b": ["a", "base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["a", "b"], ["app"]])

    def test_only_restricts_to_subgraph(self) -> None:
        edges = {"top": ["left", "right"], "left": ["base"], "right": ["base"], "base": []}
        self.assertEqual(plan_waves(edges, only={"top", "left"}), [["left"], ["top"]])

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])


def _graph(edges: dict[str, tuple[str, ...]]) -> DependencyGraph:
    return DependencyGraph(
        modules={name: name.replace(".", "/") + ".py" for name in edges},
        edges=edges,
    )


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = _graph(
            {
                "app": ("svc.left", "svc.right"),
                "svc.left": ("core",),
                "svc.right": ("core",),
                "core": (),
                "tool": ("svc.right",),
                "unrelated": (),
            }
        )

    def test_transitive_impact(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["core.py"]),
            ["app", "core", "svc.left", "svc.right", "tool"],
        )

    def test_minimal_impact(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["svc/left.py"]), ["app", "svc.left"])
        self.assertEqual(impacted_modules(self.graph, ["app.py"]), ["app"])

    def test_path_normalization_and_unknown_paths(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["./svc\\right.py", "README.md", "svc/right.py"]),
            ["app", "svc.right", "tool"],
        )
        self.assertEqual(impacted_modules(self.graph, []), [])

    def test_impact_through_cycle(self) -> None:
        graph = _graph({"a": ("b",), "b": ("a",), "c": ("b",), "d": ()})
        self.assertEqual(impacted_modules(graph, ["a.py"]), ["a", "b", "c"])


class TestSummary(TreeTestCase):
    def test_summary_and_json_end_to_end(self) -> None:
        self.write("pkg/__init__.py", "")
        self.write("pkg/base.py", "")
        self.write("pkg/left.py", "from .base import x\n")
        self.write("pkg/right.py", "from pkg import base\n")
        self.write("pkg/top.py", "from . import left, right\n")
        self.write("pkg/ping.py", "from . import pong\n")
        self.write("pkg/pong.py", "from . import ping\n")
        self.write("pkg/bad.py", "class (:\n")

        graph = build_dependency_graph(self.root)
        summary = summarize(graph, ["pkg/left.py"])

        self.assertEqual(
            summary,
            {
                "node_count": 8,
                "edge_count": 6,
                "cycles": [["pkg.ping", "pkg.pong"]],
                "waves": [
                    ["pkg", "pkg.bad", "pkg.base", "pkg.ping", "pkg.pong"],
                    ["pkg.left", "pkg.right"],
                    ["pkg.top"],
                ],
                "impacted_modules": ["pkg.left", "pkg.top"],
                "impacted_waves": [["pkg.left"], ["pkg.top"]],
                "syntax_errors": ["pkg/bad.py"],
            },
        )
        text = to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, to_json(summarize(build_dependency_graph(self.root), ["pkg/left.py"])))
        self.assertTrue(text.endswith("\n"))

    def test_summary_without_changes(self) -> None:
        summary = summarize(_graph({"a": ()}))
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])
        self.assertEqual(summary["node_count"], 1)
        self.assertEqual(summary["edge_count"], 0)


if __name__ == "__main__":
    unittest.main()
