import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dep_graph_ast_l23_b00 import (
    build_graph_from_sources,
    build_module_graph,
    module_name_for,
    resolve_relative,
)
from repo_ready.dep_graph_planner_l23_b00 import (
    find_cycles,
    impacted_modules,
    plan_waves,
    summarize,
    summary_to_json,
)

DIAMOND = {
    "app/__init__.py": "",
    "app/base.py": "VALUE = 1\n",
    "app/left.py": "from app import base\n",
    "app/right.py": "import app.base\n",
    "app/top.py": "from app.left import x\nfrom app.right import y\n",
}


class TestModuleNames(unittest.TestCase):
    def test_module_name_for(self) -> None:
        self.assertEqual(module_name_for("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_for("./pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_for("pkg\\mod.py"), "pkg.mod")
        self.assertIsNone(module_name_for("pkg/readme.txt"))
        self.assertIsNone(module_name_for("my-pkg/mod.py"))
        self.assertIsNone(module_name_for("__init__.py"))

    def test_resolve_relative(self) -> None:
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 1, None), "pkg.sub")
        self.assertEqual(resolve_relative("pkg.sub.mod", False, 2, "util"), "pkg.util")
        self.assertEqual(resolve_relative("pkg.sub", True, 1, "mod"), "pkg.sub.mod")
        self.assertIsNone(resolve_relative("pkg.mod", False, 3, None))


class TestExtraction(unittest.TestCase):
    def test_diamond_edges(self) -> None:
        graph = build_graph_from_sources(DIAMOND)
        self.assertEqual(
            graph.edges,
            {
                "app": (),
                "app.base": (),
                "app.left": ("app.base",),
                "app.right": ("app.base",),
                "app.top": ("app.left", "app.right"),
            },
        )
        self.assertEqual(graph.modules["app.top"], "app/top.py")
        self.assertEqual(graph.syntax_errors, ())

    def test_relative_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "from .core import Engine\n",
                "pkg/core.py": "from . import util\nfrom .sub.deep import thing\n",
                "pkg/util.py": "",
                "pkg/sub/__init__.py": "from .. import util\n",
                "pkg/sub/deep.py": "from ..core import Engine\nfrom ...outside import nope\n",
            }
        )
        self.assertEqual(graph.edges["pkg"], ("pkg.core",))
        self.assertEqual(graph.edges["pkg.core"], ("pkg.sub.deep", "pkg.util"))
        self.assertEqual(graph.edges["pkg.sub"], ("pkg.util",))
        self.assertEqual(graph.edges["pkg.sub.deep"], ("pkg.core",))

    def test_external_self_and_local_imports(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/a.py": textwrap.dedent(
                    """\
                    import os
                    import json as j
                    from pkg import a
                    from pkg.b import *

                    def lazy():
                        import pkg.c.missing
                    """
                ),
                "pkg/b.py": "",
                "pkg/c.py": "",
            }
        )
        self.assertEqual(graph.edges["pkg.a"], ("pkg.b", "pkg.c"))

    def test_syntax_error_keeps_node_without_edges(self) -> None:
        graph = build_graph_from_sources(
            {
                "pkg/__init__.py": "",
                "pkg/broken.py": "import pkg.ok\ndef oops(:\n",
                "pkg/ok.py": "",
                "pkg/user.py": "from pkg import broken\n",
            }
        )
        self.assertEqual(graph.syntax_errors, ("pkg/broken.py",))
        self.assertEqual(graph.edges["pkg.broken"], ())
        self.assertEqual(graph.edges["pkg.user"], ("pkg.broken",))

    def test_duplicate_module_prefers_first_path(self) -> None:
        graph = build_graph_from_sources({"pkg/__init__.py": "import other\n", "pkg.py": "", "other.py": ""})
        self.assertEqual(graph.modules["pkg"], "pkg.py")
        self.assertEqual(graph.edges["pkg"], ())

    def test_build_module_graph_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relpath, source in DIAMOND.items():
                (root / relpath).parent.mkdir(parents=True, exist_ok=True)
                (root / relpath).write_text(source, encoding="utf-8")
            (root / ".hidden").mkdir()
            (root / ".hidden" / "skip.py").write_text("import app.top\n", encoding="utf-8")
            (root / "app" / "__pycache__").mkdir()
            (root / "app" / "__pycache__" / "junk.py").write_text("", encoding="utf-8")
            graph = build_module_graph(root)
        self.assertEqual(graph, build_graph_from_sources(DIAMOND))

    def test_build_module_graph_rejects_missing_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NotADirectoryError):
                build_module_graph(Path(tmp) / "missing")


class TestCycles(unittest.TestCase):
    def test_acyclic_graph_has_no_cycles(self) -> None:
        self.assertEqual(find_cycles(build_graph_from_sources(DIAMOND).edges), [])

    def test_canonical_sorted_components(self) -> None:
        edges = {
            "z": ["y"],
            "y": ["x"],
            "x": ["z", "a"],
            "c": ["b"],
            "b": ["c"],
            "a": [],
            "self": ["self"],
        }
        self.assertEqual(find_cycles(edges), [["b", "c"], ["self"], ["x", "y", "z"]])

    def test_cycles_independent_of_input_order(self) -> None:
        forward = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["a"]}
        backward = {key: list(reversed(value)) for key, value in reversed(list(forward.items()))}
        self.assertEqual(find_cycles(forward), find_cycles(backward))
        self.assertEqual(find_cycles(forward), [["a", "b", "c"]])

    def test_cycle_from_source_imports(self) -> None:
        graph = build_graph_from_sources({"p/__init__.py": "", "p/a.py": "from . import b\n", "p/b.py": "from .a import f\n"})
        self.assertEqual(find_cycles(graph.edges), [["p.a", "p.b"]])

    def test_deep_chain_does_not_recurse(self) -> None:
        edges = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(5000)}
        edges["m05000"] = ["m00000"]
        self.assertEqual(len(find_cycles(edges)[0]), 5001)


class TestWaves(unittest.TestCase):
    def test_diamond_waves(self) -> None:
        plan = plan_waves(build_graph_from_sources(DIAMOND).edges)
        self.assertEqual(plan.waves, [["app", "app.base"], ["app.left", "app.right"], ["app.top"]])
        self.assertEqual(plan.blocked, [])

    def test_waves_sorted_and_include_undeclared_nodes(self) -> None:
        plan = plan_waves({"zeta": ["dep"], "alpha": ["dep"], "mid": ["alpha", "zeta"]})
        self.assertEqual(plan.waves, [["dep"], ["alpha", "zeta"], ["mid"]])

    def test_cycles_and_dependents_are_blocked(self) -> None:
        plan = plan_waves({"a": ["b"], "b": ["a"], "c": ["a"], "d": [], "e": ["d"], "s": ["s"]})
        self.assertEqual(plan.waves, [["d"], ["e"]])
        self.assertEqual(plan.blocked, ["a", "b", "c", "s"])


class TestImpact(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_graph_from_sources(
            {
                **DIAMOND,
                "app/cli.py": "from app import top\n",
                "app/standalone.py": "",
            }
        )

    def test_transitive_impact(self) -> None:
        self.assertEqual(
            impacted_modules(self.graph, ["app/base.py"]),
            ["app.base", "app.cli", "app.left", "app.right", "app.top"],
        )

    def test_impact_of_mid_level_change(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["./app/left.py"]), ["app.cli", "app.left", "app.top"])

    def test_leaf_and_unknown_paths(self) -> None:
        self.assertEqual(impacted_modules(self.graph, ["app/cli.py", "docs/readme.md", "nope.py"]), ["app.cli"])
        self.assertEqual(impacted_modules(self.graph, []), [])

    def test_impact_through_cycle(self) -> None:
        graph = build_graph_from_sources(
            {"a.py": "import b\n", "b.py": "import a\n", "c.py": "import b\n", "d.py": ""}
        )
        self.assertEqual(impacted_modules(graph, ["a.py"]), ["a", "b", "c"])


class TestSummary(unittest.TestCase):
    def test_summary_fields(self) -> None:
        graph = build_graph_from_sources(
            {
                **DIAMOND,
                "app/loop_a.py": "from app import loop_b\n",
                "app/loop_b.py": "from app import loop_a\n",
                "app/bad.py": "def (\n",
            }
        )
        summary = summarize(graph, ["app/left.py"])
        self.assertEqual(
            summary,
            {
                "node_count": 8,
                "edge_count": 6,
                "cycles": [["app.loop_a", "app.loop_b"]],
                "waves": [["app", "app.bad", "app.base"], ["app.left", "app.right"], ["app.top"]],
                "blocked": ["app.loop_a", "app.loop_b"],
                "impacted_modules": ["app.left", "app.top"],
                "impacted_waves": [["app.left"], ["app.top"]],
                "syntax_errors": ["app/bad.py"],
            },
        )

    def test_json_round_trip_is_stable(self) -> None:
        summary = summarize(build_graph_from_sources(DIAMOND), ["app/base.py"])
        text = summary_to_json(summary)
        self.assertEqual(json.loads(text), summary)
        self.assertEqual(text, summary_to_json(json.loads(text)))
        self.assertTrue(text.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
