import os
import tempfile
import unittest

from repo_ready.mit_vs_proprietary_manifest_audit import (
    ManifestAuditError,
    audit_manifest_files,
    audit_manifest_lines,
    normalize_path,
)

PROP = ["engine", "private/core"]


class TestNormalize(unittest.TestCase):
    def test_normalize(self) -> None:
        self.assertEqual(normalize_path("./a//b/../c\\d/"), "a/c/d")
        self.assertEqual(normalize_path(" . "), "")


class TestAuditLines(unittest.TestCase):
    def test_clean_manifest(self) -> None:
        r = audit_manifest_lines(["# c", "", "src/a.py", "include README.md"], PROP)
        self.assertTrue(r["ok"])
        self.assertEqual(r["entries_checked"], 2)
        self.assertEqual(r["violations"], [])

    def test_plain_path_violation(self) -> None:
        r = audit_manifest_lines(["src/a.py", "engine/core.py"], PROP, source="m.txt")
        self.assertFalse(r["ok"])
        self.assertEqual(
            r["violations"],
            [{"source": "m.txt", "line": 2, "entry": "engine/core.py", "matched": "engine"}],
        )

    def test_component_boundary(self) -> None:
        r = audit_manifest_lines(["engine_docs/x.md", "private/corex/y"], PROP)
        self.assertTrue(r["ok"])

    def test_path_normalisation_evasion(self) -> None:
        r = audit_manifest_lines(["./src/../engine/a.py", "private\\core\\b"], PROP)
        self.assertEqual([v["matched"] for v in r["violations"]], ["engine", "private/core"])

    def test_exact_prefix(self) -> None:
        self.assertFalse(audit_manifest_lines(["engine"], PROP)["ok"])

    def test_directives(self) -> None:
        lines = [
            "include engine/a.py src/b.py",
            "graft engine",
            "recursive-include engine *.py",
            "recursive-include src *.py",
            "global-include engine/*.py",
            "graft private",
            "exclude engine/z.py",
            "prune engine",
            "recursive-exclude engine *",
            "global-exclude *.pyc",
        ]
        r = audit_manifest_lines(lines, PROP)
        self.assertEqual([v["line"] for v in r["violations"]], [1, 2, 3, 5, 6])
        self.assertEqual(r["violations"][-1]["matched"], "private/core")

    def test_glob_entries(self) -> None:
        r = audit_manifest_lines(["eng*/x.py", "src/*.py", "*/a.py", "graft e*"], PROP)
        self.assertEqual([v["line"] for v in r["violations"]], [1, 3, 4])

    def test_case_sensitive(self) -> None:
        self.assertTrue(audit_manifest_lines(["Engine/a.py"], PROP)["ok"])

    def test_deterministic_order_and_prefixes(self) -> None:
        r = audit_manifest_lines(["engine/b", "engine/a"], ["private/core", "./engine/", "engine"])
        self.assertEqual(r["proprietary_paths"], ["engine", "private/core"])
        self.assertEqual([v["entry"] for v in r["violations"]], ["engine/b", "engine/a"])
        self.assertEqual(r, audit_manifest_lines(["engine/b", "engine/a"], PROP))

    def test_invalid_prefixes(self) -> None:
        with self.assertRaises(ManifestAuditError):
            audit_manifest_lines(["a"], [])
        with self.assertRaises(ManifestAuditError):
            audit_manifest_lines(["a"], ["."])
        with self.assertRaises(ManifestAuditError):
            audit_manifest_lines(["a"], "engine")


class TestAuditFiles(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, name: str, text: str) -> None:
        with open(os.path.join(self.root, name), "w", encoding="utf-8") as fh:
            fh.write(text)

    def test_aggregate(self) -> None:
        self._write("MANIFEST.in", "include src/a.py\ngraft engine\n")
        self._write("list.txt", "engine/x\n")
        r = audit_manifest_files(self.root, ["MANIFEST.in", "list.txt"], PROP)
        self.assertEqual(r["manifests"], ["MANIFEST.in", "list.txt"])
        self.assertEqual(r["entries_checked"], 3)
        self.assertEqual(
            [(v["source"], v["line"]) for v in r["violations"]],
            [("MANIFEST.in", 2), ("list.txt", 1)],
        )
        self.assertFalse(r["ok"])

    def test_clean(self) -> None:
        self._write("MANIFEST.in", "include LICENSE\n")
        self.assertTrue(audit_manifest_files(self.root, ["MANIFEST.in"], PROP)["ok"])

    def test_errors(self) -> None:
        with self.assertRaises(ManifestAuditError):
            audit_manifest_files(self.root, ["missing.txt"], PROP)
        with self.assertRaises(ManifestAuditError):
            audit_manifest_files(self.root, [], PROP)
        with self.assertRaises(ManifestAuditError):
            audit_manifest_files(self.root, "MANIFEST.in", PROP)


if __name__ == "__main__":
    unittest.main()
