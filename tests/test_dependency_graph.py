import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.dependency_graph import build_internal_import_graph


class DependencyGraphTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()

    def write(self, rel: str, text: str = "") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path


class TestHappyPath(DependencyGraphTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("src/pkg/__init__.py", "from .core import Engine\n")
        self.write(
            "src/pkg/core.py",
            """\
            import os
            from pkg import util

            def lazy():
                import pkg.sub.leaf
            """,
        )
        self.write("src/pkg/util.py", "import json\n")
        self.write("src/pkg/sub/__init__.py", "")
        self.write("src/pkg/sub/leaf.py", "from .. import util\nfrom ..util import helper\n")

    def test_full_result(self) -> None:
        self.assertEqual(
            build_internal_import_graph(self.root),
            {
                "modules": {
                    "pkg": "src/pkg/__init__.py",
                    "pkg.core": "src/pkg/core.py",
                    "pkg.sub": "src/pkg/sub/__init__.py",
                    "pkg.sub.leaf": "src/pkg/sub/leaf.py",
                    "pkg.util": "src/pkg/util.py",
                },
                "imports": {
                    "pkg": ["pkg.core"],
                    "pkg.core": ["pkg.sub.leaf", "pkg.util"],
                    "pkg.sub": [],
                    "pkg.sub.leaf": ["pkg.util"],
                    "pkg.util": [],
                },
                "imported_by": {
                    "pkg": [],
                    "pkg.core": ["pkg"],
                    "pkg.sub": [],
                    "pkg.sub.leaf": ["pkg.core"],
                    "pkg.util": ["pkg.core", "pkg.sub.leaf"],
                },
                "fan_in": {"pkg": 0, "pkg.core": 1, "pkg.sub": 0, "pkg.sub.leaf": 1, "pkg.util": 2},
                "fan_out": {"pkg": 1, "pkg.core": 2, "pkg.sub": 0, "pkg.sub.leaf": 1, "pkg.util": 0},
                "cycles": [],
                "parse_errors": [],
            },
        )

    def test_accepts_string_root_and_is_repeatable(self) -> None:
        first = build_internal_import_graph(str(self.root))
        self.assertEqual(first, build_internal_import_graph(self.root))
        self.assertEqual(list(first["modules"]), sorted(first["modules"]))

    def test_custom_package_dir(self) -> None:
        self.write("lib/app/__init__.py", "")
        self.write("lib/app/main.py", "from app import helpers\n")
        self.write("lib/app/helpers.py", "")
        graph = build_internal_import_graph(self.root, package_dir="lib")
        self.assertEqual(
            graph["modules"],
            {"app": "lib/app/__init__.py", "app.helpers": "lib/app/helpers.py", "app.main": "lib/app/main.py"},
        )
        self.assertEqual(graph["imports"]["app.main"], ["app.helpers"])

    def test_package_dir_dot_scans_root(self) -> None:
        self.write("tool.py", "import pkg.util\n")
        graph = build_internal_import_graph(self.root, package_dir=".")
        self.assertEqual(graph["modules"]["tool"], "tool.py")
        self.assertEqual(graph["modules"]["src.pkg.util"], "src/pkg/util.py")
        self.assertEqual(graph["imports"]["tool"], [])


class TestCycles(DependencyGraphTestCase):
    def test_two_module_cycle(self) -> None:
        self.write("src/a.py", "import b\n")
        self.write("src/b.py", "from a import thing\n")
        graph = build_internal_import_graph(self.root)
        self.assertEqual(graph["cycles"], [["a", "b"]])
        self.assertEqual(graph["fan_in"], {"a": 1, "b": 1})
        self.assertEqual(graph["fan_out"], {"a": 1, "b": 1})

    def test_multiple_cycles_sorted(self) -> None:
        self.write("src/z1.py", "import z2\n")
        self.write("src/z2.py", "import z3\n")
        self.write("src/z3.py", "import z1\n")
        self.write("src/a1.py", "import a2\n")
        self.write("src/a2.py", "import a1\nimport z1\n")
        self.write("src/solo.py", "import a1\n")
        graph = build_internal_import_graph(self.root)
        self.assertEqual(graph["cycles"], [["a1", "a2"], ["z1", "z2", "z3"]])
        self.assertEqual(graph["fan_in"]["a1"], 2)
        self.assertEqual(graph["fan_in"]["z1"], 2)

    def test_self_import_is_not_a_cycle(self) -> None:
        self.write("src/me.py", "import me\nfrom . import me as again\n")
        graph = build_internal_import_graph(self.root)
        self.assertEqual(graph["imports"], {"me": []})
        self.assertEqual(graph["cycles"], [])

    def test_package_init_cycle_through_relative_import(self) -> None:
        self.write("src/pkg/__init__.py", "from . import mod\n")
        self.write("src/pkg/mod.py", "import pkg\n")
        self.assertEqual(build_internal_import_graph(self.root)["cycles"], [["pkg", "pkg.mod"]])

    def test_long_chain_cycle_does_not_recurse(self) -> None:
        count = 1500
        for index in range(count):
            self.write(f"src/m{index:04d}.py", f"import m{(index + 1) % count:04d}\n")
        graph = build_internal_import_graph(self.root)
        self.assertEqual(len(graph["cycles"]), 1)
        self.assertEqual(len(graph["cycles"][0]), count)


class TestImportResolution(DependencyGraphTestCase):
    def test_external_and_stdlib_imports_are_ignored(self) -> None:
        self.write("src/app.py", "import os\nimport requests\nfrom collections import abc\n")
        graph = build_internal_import_graph(self.root)
        self.assertEqual(graph["imports"], {"app": []})
        self.assertEqual(graph["fan_out"], {"app": 0})

    def test_from_import_of_name_maps_to_module(self) -> None:
        self.write("src/pkg/__init__.py", "")
        self.write("src/pkg/core.py", "")
        self.write("src/user.py", "from pkg.core import Engine, make\nimport pkg.core.deeper\n")
        self.assertEqual(build_internal_import_graph(self.root)["imports"]["user"], ["pkg.core"])

    def test_from_package_import_mixes_names_and_submodules(self) -> None:
        self.write("src/pkg/__init__.py", "VALUE = 1\n")
        self.write("src/pkg/sub.py", "")
        self.write("src/user.py", "from pkg import VALUE, sub\n")
        self.assertEqual(build_internal_import_graph(self.root)["imports"]["user"], ["pkg", "pkg.sub"])

    def test_relative_import_beyond_top_level_is_dropped(self) -> None:
        self.write("src/top.py", "from .. import other\nfrom ... import more\n")
        self.write("src/other.py", "")
        self.assertEqual(build_internal_import_graph(self.root)["imports"]["top"], [])

    def test_duplicate_imports_count_once(self) -> None:
        self.write("src/a.py", "import b\nimport b\nfrom b import x\n")
        self.write("src/b.py", "")
        graph = build_internal_import_graph(self.root)
        self.assertEqual(graph["fan_out"]["a"], 1)
        self.assertEqual(graph["fan_in"]["b"], 1)

    def test_module_and_package_with_same_name_prefers_first_path(self) -> None:
        self.write("src/dup.py", "")
        self.write("src/dup/__init__.py", "")
        self.assertEqual(build_internal_import_graph(self.root)["modules"], {"dup": "src/dup.py"})


class TestEdgeCases(DependencyGraphTestCase):
    def test_empty_package_dir(self) -> None:
        (self.root / "src").mkdir()
        self.assertEqual(
            build_internal_import_graph(self.root),
            {
                "modules": {},
                "imports": {},
                "imported_by": {},
                "fan_in": {},
                "fan_out": {},
                "cycles": [],
                "parse_errors": [],
            },
        )

    def test_syntax_error_is_reported_without_content(self) -> None:
        self.write("src/bad.py", "password = 'hunter2'\ndef broken(:\n")
        self.write("src/good.py", "import bad\n")
        graph = build_internal_import_graph(self.root)
        self.assertEqual(graph["parse_errors"], ["src/bad.py"])
        self.assertEqual(graph["modules"], {"good": "src/good.py"})
        self.assertEqual(graph["imports"], {"good": []})
        self.assertNotIn("hunter2", repr(graph))

    def test_skips_hidden_cache_and_non_identifier_paths(self) -> None:
        self.write("src/.hidden/secret.py", "")
        self.write("src/__pycache__/cached.py", "")
        self.write("src/my-script.py", "")
        self.write("src/notes.txt", "")
        self.write("src/kept.py", "")
        self.assertEqual(build_internal_import_graph(self.root)["modules"], {"kept": "src/kept.py"})

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_followed(self) -> None:
        self.write("src/real.py", "")
        outside = self.root.parent / "outside"
        outside.mkdir()
        (outside / "external.py").write_text("", encoding="utf-8")
        try:
            os.symlink(outside / "external.py", self.root / "src" / "linked.py")
            os.symlink(outside, self.root / "src" / "linkeddir", target_is_directory=True)
        except OSError:
            self.skipTest("cannot create symlinks")
        self.assertEqual(build_internal_import_graph(self.root)["modules"], {"real": "src/real.py"})

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_internal_import_graph(self.root / "missing")

    def test_missing_package_dir_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            build_internal_import_graph(self.root)

    def test_package_dir_must_stay_inside_root(self) -> None:
        for package_dir in ("../other", "/abs/path", "src/../../x"):
            with self.subTest(package_dir=package_dir), self.assertRaises(ValueError):
                build_internal_import_graph(self.root, package_dir=package_dir)

    def test_package_dir_is_keyword_only(self) -> None:
        (self.root / "src").mkdir()
        with self.assertRaises(TypeError):
            build_internal_import_graph(self.root, "src")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
