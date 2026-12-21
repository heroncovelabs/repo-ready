import dataclasses
import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.python_imports import (
    ImportViolation,
    check_layer_boundaries,
    detect_import_cycles,
)


class ImportsTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()
        self.outside = Path(tmp.name).resolve() / "outside"
        self.outside.mkdir()

    def write(self, rel: str, text: str = "") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def cycles(self) -> list[tuple[str, ...]]:
        return [v.cycle for v in detect_import_cycles(self.root)]

    def layers(self, *rules: tuple[str, str]) -> list[tuple[str, int, str, str]]:
        return [
            (v.relpath, v.line, v.importer, v.imported)
            for v in check_layer_boundaries(self.root, rules)
        ]


class TestViolation(ImportsTestCase):
    def test_violation_is_frozen(self) -> None:
        violation = ImportViolation("a.py", 1, "import-cycle", "a", "b", "m", ("a", "b"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            violation.line = 2  # type: ignore[misc]


class TestDetectImportCycles(ImportsTestCase):
    def test_two_module_cycle(self) -> None:
        self.write("pkg/__init__.py")
        self.write("pkg/b.py", "import pkg.a\n")
        self.write("pkg/a.py", "import os\n\nfrom pkg import b\n")
        violations = detect_import_cycles(self.root)
        self.assertEqual(
            violations,
            [
                ImportViolation(
                    relpath="pkg/a.py",
                    line=3,
                    rule="import-cycle",
                    importer="pkg.a",
                    imported="pkg.b",
                    message="import cycle: pkg.a -> pkg.b -> pkg.a",
                    cycle=("pkg.a", "pkg.b"),
                )
            ],
        )

    def test_relative_imports_and_src_layout(self) -> None:
        self.write("src/pkg/__init__.py", "from .core import run\n")
        self.write("src/pkg/core.py", "from .util import helper\n")
        self.write("src/pkg/util.py", "from .. import pkg\nfrom . import core\n")
        self.assertEqual(self.cycles(), [("pkg.core", "pkg.util")])

    def test_shortest_cycle_through_smallest_module(self) -> None:
        self.write("a.py", "import b\n")
        self.write("b.py", "import c\nimport a\n")
        self.write("c.py", "import a\n")
        violations = detect_import_cycles(self.root)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].cycle, ("a", "b"))
        self.assertEqual((violations[0].relpath, violations[0].line), ("a.py", 1))

    def test_separate_cycles_are_reported_separately(self) -> None:
        self.write("x1.py", "import x2\n")
        self.write("x2.py", "import x1\n")
        self.write("y1.py", "import y2\n")
        self.write("y2.py", "import y3\n")
        self.write("y3.py", "import y1\n")
        self.assertEqual(self.cycles(), [("x1", "x2"), ("y1", "y2", "y3")])

    def test_acyclic_graph_and_self_import_are_clean(self) -> None:
        self.write("a.py", "import b\nimport a\n")
        self.write("b.py", "import c\n")
        self.write("c.py", "import os, sys\nfrom json import loads\n")
        self.assertEqual(detect_import_cycles(self.root), [])

    def test_type_checking_imports_are_ignored(self) -> None:
        self.write("a.py", "import b\n")
        self.write(
            "b.py",
            """\
            from typing import TYPE_CHECKING
            import typing

            if TYPE_CHECKING:
                import a
            if typing.TYPE_CHECKING:
                from a import thing
            """,
        )
        self.assertEqual(self.cycles(), [])

    def test_nested_imports_are_found(self) -> None:
        self.write("a.py", "import b\n")
        self.write(
            "b.py",
            """\
            def load():
                try:
                    pass
                except ImportError:
                    import a
            """,
        )
        violations = detect_import_cycles(self.root)
        self.assertEqual([v.cycle for v in violations], [("a", "b")])
        self.assertEqual(violations[0].relpath, "a.py")

    def test_unresolvable_relative_imports_are_skipped(self) -> None:
        self.write("a.py", "from . import b\nfrom .. import c\n")
        self.write("b.py", "import a\n")
        self.write("pkg/__init__.py", "from ... import a\n")
        self.assertEqual(self.cycles(), [])

    def test_missing_or_empty_root_returns_empty(self) -> None:
        self.assertEqual(detect_import_cycles(self.root), [])
        self.assertEqual(detect_import_cycles(self.root / "missing"), [])
        file_root = self.write("file.py", "import os\n")
        self.assertEqual(detect_import_cycles(file_root), [])

    def test_malformed_and_unusual_files_are_skipped(self) -> None:
        self.write("a.py", "import b\n")
        self.write("b.py", "import a\ndef broken(:\n")
        self.write("c.py", "import d\n")
        (self.root / "d.py").write_bytes(b"import c\x00\n")
        self.write("my-scripts/e.py", "import a\n")
        self.write(".hidden/f.py", "import a\n")
        self.write("__pycache__/g.py", "import a\n")
        (self.root / "h.py").write_bytes(b"\xff\xfe import a")
        self.assertEqual(detect_import_cycles(self.root), [])

    def test_symlinks_are_not_followed(self) -> None:
        (self.outside / "b.py").write_text("import a\n", encoding="utf-8")
        (self.outside / "pkg").mkdir()
        (self.outside / "pkg" / "c.py").write_text("import a\n", encoding="utf-8")
        self.write("a.py", "import b\nimport linked.c\n")
        os.symlink(self.outside / "b.py", self.root / "b.py")
        os.symlink(self.outside / "pkg", self.root / "linked")
        self.assertEqual(detect_import_cycles(self.root), [])

    def test_deterministic(self) -> None:
        for name, target in (("m1", "m2"), ("m2", "m3"), ("m3", "m1"), ("n1", "n2"), ("n2", "n1")):
            self.write(f"{name}.py", f"import {target}\n")
        first = detect_import_cycles(self.root)
        self.assertEqual(first, detect_import_cycles(self.root))
        self.assertEqual(first, sorted(first))
        self.assertEqual(len(first), 2)


class TestCheckLayerBoundaries(ImportsTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("src/pkg/__init__.py")
        self.write("src/pkg/_impl/__init__.py")
        self.write("src/pkg/_impl/core.py", "from . import helpers\n")
        self.write("src/pkg/_impl/helpers.py")
        self.write(
            "src/pkg/api.py",
            """\
            import json
            from pkg._impl import core
            from ._impl.helpers import thing
            import requests
            """,
        )
        self.write("src/pkg/db.py", "from pkg.api import x\n")

    def test_public_never_imports_private(self) -> None:
        self.assertEqual(
            self.layers(("*", "*._*")),
            [
                ("src/pkg/api.py", 2, "pkg.api", "pkg._impl.core"),
                ("src/pkg/api.py", 3, "pkg.api", "pkg._impl.helpers"),
            ],
        )

    def test_explicit_package_rule_and_message(self) -> None:
        violations = check_layer_boundaries(self.root, [("pkg.db", "pkg.api")])
        self.assertEqual(len(violations), 1)
        violation = violations[0]
        self.assertEqual(violation.rule, "layer-boundary")
        self.assertEqual((violation.relpath, violation.line), ("src/pkg/db.py", 1))
        self.assertEqual(violation.cycle, ())
        self.assertIn("pkg.db imports pkg.api", violation.message)
        self.assertIn("'pkg.db' -> 'pkg.api'", violation.message)

    def test_external_imports_are_matched(self) -> None:
        self.assertEqual(
            self.layers(("pkg", "requests")),
            [("src/pkg/api.py", 4, "pkg.api", "requests")],
        )

    def test_prefix_patterns_match_whole_components_only(self) -> None:
        self.write("src/pkg/apiary.py", "from pkg._impl import core\n")
        self.assertEqual(
            self.layers(("pkg.api", "pkg._impl")),
            [
                ("src/pkg/api.py", 2, "pkg.api", "pkg._impl.core"),
                ("src/pkg/api.py", 3, "pkg.api", "pkg._impl.helpers"),
            ],
        )

    def test_no_rules_or_no_matches(self) -> None:
        self.assertEqual(self.layers(), [])
        self.assertEqual(self.layers(("pkg.db", "json")), [])
        self.assertEqual(check_layer_boundaries(self.root / "missing", [("*", "*")]), [])

    def test_duplicate_rules_are_deduplicated_and_sorted(self) -> None:
        rules = [("pkg.api", "pkg._impl"), ("*", "*._*"), ("pkg.api", "pkg._impl")]
        first = check_layer_boundaries(self.root, rules)
        self.assertEqual(len(first), 4)
        self.assertEqual(first, sorted(first))
        self.assertEqual(first, check_layer_boundaries(self.root, list(reversed(rules))))

    def test_invalid_rules_raise_value_error(self) -> None:
        for bad in (
            [("pkg",)],
            [("pkg", "")],
            [("pkg", "  ")],
            [("pkg", None)],
            ["pkg.api"],
            [("a", "b", "c")],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    check_layer_boundaries(self.root, bad)  # type: ignore[arg-type]

    def test_source_text_is_not_leaked(self) -> None:
        token = "hunter" + "2"
        self.write("src/pkg/leaky.py", f'PASSWORD = "{token}"\nfrom pkg._impl import core\n')
        violations = check_layer_boundaries(self.root, [("*", "*._*")])
        self.assertTrue(any(v.importer == "pkg.leaky" for v in violations))
        self.assertFalse(any(token in repr(v) for v in violations))


if __name__ == "__main__":
    unittest.main()
