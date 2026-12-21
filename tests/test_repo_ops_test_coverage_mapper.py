import tempfile
import unittest
from pathlib import Path

from repo_ready.repo_ops_test_coverage_mapper import (
    map_test_coverage,
    scan_test_coverage,
)


class MapTestCase(unittest.TestCase):
    def test_maps_both_naming_styles(self) -> None:
        r = map_test_coverage(
            ["src/pkg/a.py", "src/pkg/b.py", "src/pkg/c.py"],
            ["tests/test_a.py", "tests/b_test.py"],
        )
        self.assertEqual(r.mapping["src/pkg/a.py"], ["tests/test_a.py"])
        self.assertEqual(r.mapping["src/pkg/b.py"], ["tests/b_test.py"])
        self.assertEqual(r.uncovered, ["src/pkg/c.py"])
        self.assertEqual(r.coverage_ratio, 0.6667)

    def test_glue_and_non_python_ignored(self) -> None:
        r = map_test_coverage(["src/__init__.py", "src/__main__.py", "README.md"], [])
        self.assertEqual(r.uncovered, [])
        self.assertEqual(r.coverage_ratio, 1.0)

    def test_normalization_and_dedupe(self) -> None:
        r = map_test_coverage(
            [".\\src\\a.py", "./src/a.py"], ["./tests/test_a.py", "tests\\test_a.py"]
        )
        self.assertEqual(r.mapping, {"src/a.py": ["tests/test_a.py"]})

    def test_orphans_and_multiple_tests_sorted(self) -> None:
        r = map_test_coverage(
            ["src/a.py"],
            ["tests/z/test_a.py", "tests/test_a.py", "tests/test_gone.py", "tests/helper.py"],
        )
        self.assertEqual(r.mapping["src/a.py"], ["tests/test_a.py", "tests/z/test_a.py"])
        self.assertEqual(r.orphan_tests, ["tests/test_gone.py"])

    def test_invalid_input(self) -> None:
        for bad in ("src/a.py", 5, [""], [3]):
            with self.assertRaises(ValueError):
                map_test_coverage(bad, [])
        with self.assertRaises(ValueError):
            map_test_coverage([], "tests/test_a.py")

    def test_deterministic_and_to_dict(self) -> None:
        a = map_test_coverage(["src/b.py", "src/a.py"], ["tests/test_a.py"])
        b = map_test_coverage(["src/a.py", "src/b.py"], ["tests/test_a.py"])
        self.assertEqual(a, b)
        self.assertEqual(a.to_dict()["uncovered"], ["src/b.py"])


class ScanTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for rel in (
            "src/pkg/__init__.py",
            "src/pkg/a.py",
            "src/pkg/b.py",
            "src/pkg/__pycache__/a.py",
            "tests/test_a.py",
        ):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("")

    def test_scan(self) -> None:
        r = scan_test_coverage(self.root)
        self.assertEqual(r.mapping, {"src/pkg/a.py": ["tests/test_a.py"]})
        self.assertEqual(r.uncovered, ["src/pkg/b.py"])

    def test_missing_dirs_are_empty(self) -> None:
        r = scan_test_coverage(self.root, source_dir="nope", tests_dir="none")
        self.assertEqual(r.mapping, {})
        self.assertEqual(r.coverage_ratio, 1.0)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            scan_test_coverage(self.root / "missing")
        with self.assertRaises(ValueError):
            scan_test_coverage(self.root, tests_dir="../x")
        with self.assertRaises(ValueError):
            scan_test_coverage(self.root, source_dir="/abs")


if __name__ == "__main__":
    unittest.main()
