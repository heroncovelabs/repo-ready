import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_d00 import (
    DependencyGraph,
    build_dependency_graph,
    extract_imports,
    module_name_for_path,
)
from repo_ready.dep_graph_planner_l23_d00 import (
    find_cycles,
    impacted_modules,
    plan_waves,
    summarize,
    summary_to_json,
)


class RepoTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "repo"
        self.root.mkdir()

    def write(self, rel: str, text: str = "") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")


class TestModuleNames(unittest.TestCase):
    def test_module_and_package_names(self) -> None:
        self.assertEqual(module_name_for_path("pkg/core.py"), ("pkg.core", False))
        self.assertEqual(module_name_for_path("pkg/sub/__init__.py"), ("pkg.sub", True))
        self.assertEqual(module_name_for_path("top.py"), ("top", False))


class TestExtractImports(unittest.TestCase):
    KNOWN = frozenset({"pkg", "pkg.a", "pkg.b", "pkg.sub", "pkg.sub.c", "other"})

    def test_relative_imports_from_module(self) -> None:
        source = "from . import a\nfrom .sub import c\nfrom .. import nowhere\n"
        found = extract_imports(source, "pkg.b", known_modules=self.KNOWN)
        self.assertEqual(found, {"pkg", "pkg.a", "pkg.sub", "pkg.sub.c"})

    def test_relative_imports_from_package_init(self) -> None:
        found = extract_imports("from .c import thing\n", "pkg.sub", is_package=True, known_modules=self.KNOWN)
        self.assertEqual(found, {"pkg.sub.c"})
        found = extract_imports("from ..a import x\n", "pkg.sub.c", known_modules=self.KNOWN)
        self.assertEqual(found, {"pkg.a"})

    def test_relative_import_escaping_root_is_ignored(self) -> None:
        self.assertEqual(extract_imports("from ... import a\n", "pkg.b", known_modules=self.KNOWN), set())

    def test_absolute_package_local_and_external_imports(self) -> None:
        source = "import os\nimport pkg.a.attr\nimport other\nfrom json import dumps\nfrom pkg.sub import *\n"
        found = extract_imports(source, "pkg.b", known_modules=self.KNOWN)
        self.assertEqual(found, {"pkg.a", "other", "pkg.sub"})

    def test_nested_imports_and_self_import(self) -> None:
        source = "import pkg.b\ndef f():\n    from pkg import a\n"
        self.assertEqual(extract_imports(source, "pkg.b", known_modules=self.KNOWN), {"pkg", "pkg.a"})

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(SyntaxError):
            extract_imports("def broken(:\n", "pkg.a", known_modules=self.KNOWN)


class TestBuildGraph(RepoTestCase):
    def test_diamond_repository(self) -> None:
        self.write("app/__init__.py")
        self.write("app/top.py", "from . import left, right\n")
        self.write("app/left.py", "from .base import X\n")
        self.write("app/right.py", "import app.base\nimport requests\n")
        self.write("app/base.py", "X = 1\n")
        self.write("app/__pycache__/junk.py", "import app.top\n")
        self.write(".hidden/skip.py", "import app.top\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(
            graph.modules,
            {
                "app": "app/__init__.py",
                "app.base": "app/base.py",
                "app.left": "app/left.py",
                "app.right": "app/right.py",
                "app.top": "app/top.py",
            },
        )
        self.assertEqual(graph.edges["app.top"], ("app", "app.left", "app.right"))
        self.assertEqual(graph.edges["app.left"], ("app.base",))
        self.assertEqual(graph.edges["app.right"], ("app.base",))
        self.assertEqual(graph.edges["app.base"], ())
        self.assertEqual(graph.parse_errors, ())

    def test_syntax_error_file_is_node_without_edges(self) -> None:
        self.write("pkg/__init__.py")
        self.write("pkg/ok.py", "from . import bad\n")
        self.write("pkg/bad.py", "def broken(:\n    import pkg.ok\n")

        graph = build_dependency_graph(self.root)

        self.assertEqual(graph.parse_errors, ("pkg/bad.py",))
        self.assertEqual(graph.edges["pkg.bad"], ())
        self.assertEqual(graph.edges["pkg.ok"], ("pkg", "pkg.bad"))

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_dependency_graph(self.root / "missing")


class TestCycles(unittest.TestCase):
    def test_acyclic_graph_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles({"a": ["b"], "b": []}), [])

    def test_canonical_sorted_components(self) -> None:
        edges = {"z": ["y"], "y": ["x"], "x": ["z"], "c": ["b"], "b": ["c", "x"], "s": ["s"], "q": []}
        self.assertEqual(find_cycles(edges), [["b", "c"], ["s"], ["x", "y", "z"]])

    def test_result_independent_of_insertion_order(self) -> None:
        edges = {"a": ["b"], "b": ["a"], "c": ["a"]}
        reordered = {"c": ["a"], "b": ["a"], "a": ["b"]}
        self.assertEqual(find_cycles(edges), find_cycles(reordered))

    def test_deep_chain_does_not_recurse(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        edges["m05000"] = ["m00000"]
        self.assertEqual(len(find_cycles(edges)[0]), 5001)


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        edges = {"top": ["right", "left"], "left": ["base"], "right": ["base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["left", "right"], ["top"]])

    def test_waves_sorted_within_each_wave(self) -> None:
        edges = {"zeta": [], "alpha": [], "mid": ["zeta", "alpha"], "beta": []}
        self.assertEqual(plan_waves(edges), [["alpha", "beta", "zeta"], ["mid"]])

    def test_undeclared_targets_become_nodes(self) -> None:
        self.assertEqual(plan_waves({"a": ["b"]}), [["b"], ["a"]])

    def test_cycle_members_share_a_wave(self) -> None:
        edges = {"app": ["x"], "x": ["y"], "y": ["x", "base"], "base": []}
        self.assertEqual(plan_waves(edges), [["base"], ["x", "y"], ["app"]])

    def test_empty_graph(self) -> None:
        self.assertEqual(plan_waves({}), [])
        self.assertEqual(find_cycles({}), [])


class TestImpact(RepoTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("pkg/__init__.py")
        self.write("pkg/base.py")
        self.write("pkg/mid.py", "from . import base\n")
        self.write("pkg/top.py", "from .mid import thing\n")
        self.write("pkg/side.py", "import pkg.top\n")
        self.write("pkg/alone.py", "import json\n")
        self.graph = build_dependency_graph(self.root)

    def test_transitive_impact(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["pkg/base.py"]),
            ["pkg.base", "pkg.mid", "pkg.side", "pkg.top"],
        )

    def test_leaf_change_is_minimal(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["pkg/side.py"]), ["pkg.side"])
        self.assertEqual(impacted_modules(self.graph, ["pkg/alone.py"]), ["pkg.alone"])

    def test_unknown_paths_are_ignored(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["README.md", "pkg/missing.py"]), [])
        self.assertEqual(impacted_modules(self.graph, []), [])

    def test_absolute_paths_with_root(self) -> None:
        changed = [str(self.root / "pkg" / "top.py"), "/elsewhere/pkg/base.py"]
        self.assertEqual(impacted_modules(self.graph, changed, root=self.root), ["pkg.side", "pkg.top"])

    def test_impact_through_cycle(self) -> None:
        graph = DependencyGraph(
            modules={"a": "a.py", "b": "b.py", "c": "c.py", "d": "d.py"},
            edges={"a": ("b",), "b": ("a",), "c": ("a",), "d": ()},
        )
        self.assertEqual(impacted_modules(graph, ["b.py"]), ["a", "b", "c"])


class TestSummary(RepoTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("pkg/__init__.py")
        self.write("pkg/base.py")
        self.write("pkg/a.py", "from . import base, b\n")
        self.write("pkg/b.py", "from . import a\n")
        self.write("pkg/broken.py", "def (\n")
        self.graph = build_dependency_graph(self.root)

    def test_summary_fields(self) -> None:
        summary = summarize(self.graph, ["pkg/base.py"])
        self.assertEqual(
            summary,
            {
                "node_count": 5,
                "edge_count": 5,
                "cycles": [["pkg.a", "pkg.b"]],
                "waves": [["pkg", "pkg.base", "pkg.broken"], ["pkg.a", "pkg.b"]],
                "impacted_modules": ["pkg.a", "pkg.b", "pkg.base"],
                "impacted_waves": [["pkg.base"], ["pkg.a", "pkg.b"]],
                "parse_errors": ["pkg/broken.py"],
            },
        )

    def test_json_roundtrip_is_stable(self) -> None:
        summary = summarize(self.graph, ["pkg/base.py"])
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(summarize(build_dependency_graph(self.root), ["pkg/base.py"])))

    def test_summary_without_changes(self) -> None:
        summary = summarize(self.graph)
        self.assertEqual(summary["impacted_modules"], [])
        self.assertEqual(summary["impacted_waves"], [])


if __name__ == "__main__":
    unittest.main()
