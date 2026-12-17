import dataclasses
import os
import tempfile
import textwrap
import unittest
from pathlib import Path, PurePosixPath

from repo_ready.symbol_index import (
    ModuleGraph,
    SymbolDef,
    build_python_symbol_graph,
    find_impacted_modules,
)


class SymbolIndexTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()
        self.outside = Path(tmp.name).resolve() / "outside"
        self.outside.mkdir()

    def write(self, rel: str, text: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def write_package(self) -> None:
        self.write("src/pkg/__init__.py", "from .core import Engine\n")
        self.write(
            "src/pkg/core.py",
            """\
            import os
            from pkg import util

            class Engine:
                def run(self):
                    def helper():
                        pass

                async def stop(self):
                    pass

            def make():
                return Engine()
            """,
        )
        self.write("src/pkg/util.py", "def helper():\n    pass\n")
        self.write("src/pkg/sub/__init__.py", "")
        self.write("src/pkg/sub/leaf.py", "from .. import core\nfrom ..util import helper\n")
        self.write("app.py", "import pkg.sub.leaf\n")


class TestDataTypes(unittest.TestCase):
    def test_symbol_def_is_frozen(self) -> None:
        symbol = SymbolDef("m", "f", "function", "m.py", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            symbol.line = 2  # type: ignore[misc]

    def test_empty_graph_defaults(self) -> None:
        graph = ModuleGraph()
        self.assertEqual(graph.modules, {})
        self.assertEqual(graph.symbols, ())
        self.assertEqual(graph.parse_errors, ())
        self.assertEqual(find_impacted_modules(graph, ["a.py"]), [])


class TestBuildGraph(SymbolIndexTestCase):
    def test_modules_and_src_layout(self) -> None:
        self.write_package()
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(
            graph.modules,
            {
                "app": "app.py",
                "pkg": "src/pkg/__init__.py",
                "pkg.core": "src/pkg/core.py",
                "pkg.sub": "src/pkg/sub/__init__.py",
                "pkg.sub.leaf": "src/pkg/sub/leaf.py",
                "pkg.util": "src/pkg/util.py",
            },
        )

    def test_symbols_include_classes_functions_and_nested(self) -> None:
        self.write_package()
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(
            [s for s in graph.symbols if s.module == "pkg.core"],
            [
                SymbolDef("pkg.core", "Engine", "class", "src/pkg/core.py", 4),
                SymbolDef("pkg.core", "Engine.run", "function", "src/pkg/core.py", 5),
                SymbolDef("pkg.core", "Engine.run.helper", "function", "src/pkg/core.py", 6),
                SymbolDef("pkg.core", "Engine.stop", "function", "src/pkg/core.py", 9),
                SymbolDef("pkg.core", "make", "function", "src/pkg/core.py", 12),
            ],
        )

    def test_imports_and_relative_resolution(self) -> None:
        self.write_package()
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(graph.imports["pkg"], ("pkg.core",))
        self.assertEqual(graph.imports["pkg.core"], ("os", "pkg", "pkg.util"))
        self.assertEqual(graph.imports["pkg.sub.leaf"], ("pkg", "pkg.core", "pkg.util"))
        self.assertEqual(graph.imports["app"], ("pkg.sub.leaf",))

    def test_dependencies_are_internal_and_exclude_self(self) -> None:
        self.write_package()
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(
            graph.dependencies,
            {
                "app": ("pkg.sub.leaf",),
                "pkg": ("pkg.core",),
                "pkg.core": ("pkg", "pkg.util"),
                "pkg.sub": (),
                "pkg.sub.leaf": ("pkg", "pkg.core", "pkg.util"),
                "pkg.util": (),
            },
        )
        self.assertEqual(
            graph.reverse_dependencies,
            {
                "app": (),
                "pkg": ("pkg.core", "pkg.sub.leaf"),
                "pkg.core": ("pkg", "pkg.sub.leaf"),
                "pkg.sub": (),
                "pkg.sub.leaf": ("app",),
                "pkg.util": ("pkg.core", "pkg.sub.leaf"),
            },
        )

    def test_imports_inside_functions_are_found(self) -> None:
        self.write("a.py", "def f():\n    import b\n")
        self.write("b.py", "")
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(graph.dependencies["a"], ("b",))

    def test_star_and_overdeep_relative_imports(self) -> None:
        self.write("a.py", "from b import *\nfrom ... import nowhere\n")
        self.write("b.py", "")
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(graph.imports["a"], ("b",))

    def test_deterministic(self) -> None:
        self.write_package()
        self.assertEqual(
            build_python_symbol_graph(self.root), build_python_symbol_graph(self.root)
        )
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(list(graph.modules), sorted(graph.modules))
        self.assertEqual(list(graph.symbols), sorted(graph.symbols))


class TestEdgeCases(SymbolIndexTestCase):
    def test_empty_repository(self) -> None:
        self.assertEqual(build_python_symbol_graph(self.root), ModuleGraph())

    def test_root_must_be_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_python_symbol_graph(self.root / "missing")
        self.write("file.py", "")
        with self.assertRaises(NotADirectoryError):
            build_python_symbol_graph(self.root / "file.py")

    def test_malformed_files_are_reported_without_content(self) -> None:
        self.write("bad.py", "API_KEY = 'sk-secret'\ndef broken(:\n")
        (self.root / "nul.py").write_bytes(b"x = 1\x00\n")
        (self.root / "latin.py").write_bytes(b"# -*- coding: ascii -*-\nx = '\xff'\n")
        self.write("good.py", "def ok():\n    pass\n")
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(graph.parse_errors, ("bad.py", "latin.py", "nul.py"))
        self.assertEqual(list(graph.modules), ["good"])
        self.assertNotIn("sk-secret", repr(graph))

    def test_non_importable_and_skipped_paths(self) -> None:
        self.write("my-script.py", "def f():\n    pass\n")
        self.write("notes.txt", "def f(): pass\n")
        for rel in (".git/x.py", ".venv/y.py", "node_modules/z.py", "pkg/__pycache__/c.py", ".hidden/h.py"):
            self.write(rel, "def f():\n    pass\n")
        self.write("pkg/mod.py", "")
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(graph.modules, {"pkg.mod": "pkg/mod.py"})

    def test_symlinks_are_not_followed(self) -> None:
        (self.outside / "secret.py").write_text("class Leak:\n    pass\n", encoding="utf-8")
        os.symlink(self.outside / "secret.py", self.root / "leak.py")
        os.symlink(self.outside, self.root / "linked")
        self.write("real.py", "")
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(graph.modules, {"real": "real.py"})
        self.assertEqual(graph.symbols, ())

    def test_duplicate_module_name_first_path_wins(self) -> None:
        self.write("pkg/mod.py", "def a():\n    pass\n")
        self.write("src/pkg/mod.py", "def b():\n    pass\n")
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(graph.modules["pkg.mod"], "pkg/mod.py")
        self.assertEqual([s.qualname for s in graph.symbols], ["a"])

    def test_import_cycle(self) -> None:
        self.write("a.py", "import b\n")
        self.write("b.py", "import a\n")
        graph = build_python_symbol_graph(self.root)
        self.assertEqual(find_impacted_modules(graph, ["a.py"]), ["a", "b"])


class TestFindImpacted(SymbolIndexTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write_package()
        self.graph = build_python_symbol_graph(self.root)

    def test_transitive_reverse_dependencies(self) -> None:
        self.assertEqual(
            find_impacted_modules(self.graph, ["src/pkg/util.py"]),
            ["app", "pkg", "pkg.core", "pkg.sub.leaf", "pkg.util"],
        )
        self.assertEqual(find_impacted_modules(self.graph, ["app.py"]), ["app"])

    def test_accepts_paths_and_normalizes(self) -> None:
        self.assertEqual(
            find_impacted_modules(self.graph, [PurePosixPath("src/pkg/sub/leaf.py")]),
            ["app", "pkg.sub.leaf"],
        )
        self.assertEqual(
            find_impacted_modules(self.graph, ["./src\\pkg\\sub\\leaf.py"]),
            ["app", "pkg.sub.leaf"],
        )

    def test_unknown_and_unsafe_paths_are_ignored(self) -> None:
        changed = [
            "",
            ".",
            "README.md",
            "missing.py",
            "/etc/passwd",
            "C:\\repo\\app.py",
            "../repo/app.py",
            "src/../app.py",
        ]
        self.assertEqual(find_impacted_modules(self.graph, changed), [])
        self.assertEqual(find_impacted_modules(self.graph, []), [])

    def test_result_is_sorted_and_deduplicated(self) -> None:
        changed = ["src/pkg/sub/leaf.py", "app.py", "src/pkg/sub/leaf.py"]
        self.assertEqual(find_impacted_modules(self.graph, changed), ["app", "pkg.sub.leaf"])
        self.assertEqual(
            find_impacted_modules(self.graph, iter(reversed(changed))),
            ["app", "pkg.sub.leaf"],
        )


if __name__ == "__main__":
    unittest.main()
