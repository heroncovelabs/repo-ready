"""Tests for the Graded import cycle detector."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready import repo_ops_import_cycle_detector as detector
from repo_ready.repo_ops_import_cycle_detector import (
    detect_import_cycles,
    find_strongly_connected_cycles,
    format_report,
)


class TreeCase(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "public repo"
        self.root.mkdir()

    def write(self, relpath: str, text: str = "") -> Path:
        path = self.root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def cycles(self, root: Path | None = None) -> list[tuple[str, ...]]:
        return [c.modules for c in detect_import_cycles(root or self.root).cycles]

    def edges(self, root: Path | None = None) -> list[tuple[str, str]]:
        report = detect_import_cycles(root or self.root)
        return [(e.importer, e.imported) for e in report.edges]


class TestStronglyConnected(unittest.TestCase):
    def test_acyclic_and_self_loop_are_not_cycles(self) -> None:
        self.assertEqual(find_strongly_connected_cycles({}), ())
        graph = {"a": ["b", "c", "a"], "b": ["c"]}
        self.assertEqual(find_strongly_connected_cycles(graph), ())

    def test_overlapping_loops_form_one_component(self) -> None:
        graph = {"a": ["b"], "b": ["a", "c"], "c": ["b"]}
        self.assertEqual(find_strongly_connected_cycles(graph), (("a", "b", "c"),))

    def test_separate_components_are_sorted_regardless_of_order(self) -> None:
        forward = {"y": ["z"], "z": ["y"], "b": ["a", "y"], "a": ["b"]}
        backward = {k: list(reversed(v)) for k, v in reversed(forward.items())}
        expected = (("a", "b"), ("y", "z"))
        self.assertEqual(find_strongly_connected_cycles(forward), expected)
        self.assertEqual(find_strongly_connected_cycles(backward), expected)

    def test_long_cycle_does_not_recurse(self) -> None:
        size = 5000
        graph = {f"m{i}": [f"m{(i + 1) % size}"] for i in range(size)}
        (component,) = find_strongly_connected_cycles(graph)
        self.assertEqual(len(component), size)

    def test_invalid_input(self) -> None:
        for bad in ([], {"a": "b"}, {"a": 1}, {1: []}, {"a": [None]}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                find_strongly_connected_cycles(bad)
        for bad in ({"": []}, {"a": [""]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                find_strongly_connected_cycles(bad)


class TestDetect(TreeCase):
    def test_reports_cycle_with_edges_and_lines(self) -> None:
        self.write("graded/__init__.py")
        self.write("graded/a.py", "import os\nimport graded.b\n")
        self.write("graded/b.py", "def f():\n    from graded import a\n")
        report = detect_import_cycles(self.root)
        self.assertFalse(report.is_acyclic)
        self.assertEqual(
            report.to_dict()["cycles"],
            [
                {
                    "modules": ["graded.a", "graded.b"],
                    "edges": [
                        {"importer": "graded.a", "imported": "graded.b", "lines": [2]},
                        {"importer": "graded.b", "imported": "graded.a", "lines": [2]},
                    ],
                }
            ],
        )

    def test_relative_imports_and_package_attributes(self) -> None:
        self.write("pkg/__init__.py", "from .sub import thing\n")
        self.write("pkg/sub/__init__.py", "from .mod import thing\n")
        self.write("pkg/sub/mod.py", "from .. import VERSION\nthing = 1\n")
        self.assertEqual(self.cycles(), [("pkg", "pkg.sub", "pkg.sub.mod")])

    def test_package_root_prefixes_module_names(self) -> None:
        self.write("private_repo/__init__.py")
        self.write("private_repo/a.py", "from private_repo.b import x\n")
        self.write("private_repo/b.py", "from . import a\n")
        self.assertEqual(
            self.cycles(self.root / "private_repo"),
            [("private_repo.a", "private_repo.b")],
        )

    def test_relative_import_beyond_top_level_is_ignored(self) -> None:
        self.write("a.py", "from . import b\n")
        self.write("pkg/__init__.py")
        self.write("pkg/c.py", "from .. import a\n")
        self.write("b.py", "from .. import a\n")
        self.assertEqual(self.edges(), [])

    def test_namespace_packages_dotted_imports_and_star(self) -> None:
        self.write("ns/a.py", "import ns.b.attribute\nimport outside.lib\n")
        self.write("ns/b.py", "from ns.a import *\nfrom ns import missing\n")
        self.assertEqual(self.edges(), [("ns.a", "ns.b"), ("ns.b", "ns.a")])

    def test_type_checking_imports_count(self) -> None:
        self.write("a.py", "import b\n")
        self.write("b.py", "if TYPE_CHECKING:\n    import a\n")
        self.assertEqual(self.cycles(), [("a", "b")])

    def test_self_import_is_ignored(self) -> None:
        self.write("a.py", "import a\n")
        self.assertEqual(self.edges(), [])

    def test_package_wins_over_same_named_module(self) -> None:
        self.write("x.py", "import y\n")
        self.write("x/__init__.py")
        self.write("y.py", "import x\n")
        report = detect_import_cycles(self.root)
        self.assertEqual(dict(report.modules)["x"], "x/__init__.py")
        self.assertTrue(report.is_acyclic)

    def test_skipped_locations_and_symlinks(self) -> None:
        self.write("a.py")
        for relpath in (".hidden/h.py", "__pycache__/c.py", "node_modules/n.py",
                        "bad-dir/d.py", "bad-name.py", "notes.txt"):
            self.write(relpath, "import a\n")
        try:
            os.symlink(self.root / "a.py", self.root / "link.py")
        except OSError:
            self.skipTest("symlinks unavailable")
        report = detect_import_cycles(self.root)
        self.assertEqual(report.modules, (("a", "a.py"),))

    def test_parse_errors_keep_modules_and_hide_content(self) -> None:
        self.write("a.py", "import broken\n")
        self.write("broken.py", "import a\ndef (secret_value\n")
        report = detect_import_cycles(self.root)
        self.assertEqual(report.parse_errors, ("broken.py",))
        self.assertEqual(self.edges(), [("a", "broken")])
        text = format_report(report)
        self.assertIn("incomplete, could not analyse:\n  broken.py\n", text)
        self.assertNotIn("secret_value", text)

    def test_oversized_file_is_listed(self) -> None:
        self.write("a.py", "import os\n")
        with mock.patch.object(detector, "MAX_FILE_BYTES", 3):
            self.assertEqual(detect_import_cycles(self.root).parse_errors, ("a.py",))

    def test_invalid_root(self) -> None:
        with self.assertRaises(TypeError):
            detect_import_cycles(None)
        with self.assertRaises(TypeError):
            detect_import_cycles(b"src")
        with self.assertRaises(ValueError):
            detect_import_cycles("")
        with self.assertRaises(NotADirectoryError):
            detect_import_cycles(self.root / "absent")
        with self.assertRaises(NotADirectoryError):
            detect_import_cycles(self.write("a.py"))

    def test_package_root_needs_identifier_name(self) -> None:
        self.write("__init__.py")
        with self.assertRaises(ValueError):
            detect_import_cycles(self.root)

    def test_report_is_deterministic_and_host_independent(self) -> None:
        self.write("a.py", "import b\nimport b\n")
        self.write("b.py", "import a\n")
        report = detect_import_cycles(str(self.root))
        self.assertEqual(report, detect_import_cycles(self.root))
        self.assertEqual(
            format_report(report),
            "Graded import cycle report\n"
            "modules: 2\n"
            "cycles: 1\n"
            "cycle 1: a, b\n"
            "  a -> b (a.py: line 1, 2)\n"
            "  b -> a (b.py: line 1)\n"
            "The Ormas team\n",
        )
        self.assertNotIn(str(self.root), json.dumps(report.to_dict()))


if __name__ == "__main__":
    unittest.main()
