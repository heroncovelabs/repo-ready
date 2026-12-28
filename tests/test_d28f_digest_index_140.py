import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_140 import (
    DEFAULT_ALLOWED_MODES,
    DigestIndex,
    DigestIndexError,
    FileChange,
    FileRecord,
    IndexDiff,
    Rename,
    build_index,
    diff_indexes,
    format_index,
    index_digest,
    index_directory,
    is_ignored,
    mode_violations,
    parse_index,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


A, B, C = sha(b"a"), sha(b"b"), sha(b"c")


def rec(path: str, digest: str = A, size: int = 1, mode: int = 0o644) -> FileRecord:
    return FileRecord(path, digest, size, mode)


class TestFileRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = rec("src/a.py", mode=0o755)
        self.assertEqual((record.path, record.sha256, record.size, record.mode), ("src/a.py", A, 1, 0o755))

    def test_boundary_values(self) -> None:
        self.assertEqual(rec("x", size=0, mode=0).size, 0)
        self.assertEqual(rec("x", mode=0o7777).mode, 0o7777)

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "./a", "a/../b", "a/", "a\\b", "a\nb", " a", "a\0", 3, None):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                rec(path)  # type: ignore[arg-type]

    def test_rejects_bad_digest_size_and_mode(self) -> None:
        cases = [
            {"digest": A.upper()},
            {"digest": A[:-1]},
            {"digest": A + "0"},
            {"digest": "g" * 64},
            {"digest": None},
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"mode": -1},
            {"mode": 0o10000},
            {"mode": "644"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(DigestIndexError):
                rec("x", **kwargs)  # type: ignore[arg-type]

    def test_from_mapping(self) -> None:
        self.assertEqual(FileRecord.from_mapping({"path": "a", "sha256": A, "size": 1}), rec("a"))
        self.assertEqual(FileRecord.from_mapping({"path": "a", "sha256": A, "size": 1, "mode": 0o755}).mode, 0o755)

    def test_from_mapping_rejects_malformed(self) -> None:
        for data in (
            {"path": "a", "sha256": A},
            {"path": "a", "sha256": A, "size": 1, "owner": "root"},
            ["a", A, 1],
            "a",
        ):
            with self.subTest(data=data), self.assertRaises(DigestIndexError):
                FileRecord.from_mapping(data)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DigestIndexError, ValueError))


class TestIgnore(unittest.TestCase):
    def test_component_globs(self) -> None:
        self.assertTrue(is_ignored("pkg/mod.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("a/__pycache__/x.py", ["__pycache__"]))
        self.assertFalse(is_ignored("pkg/mod.py", ["*.pyc"]))

    def test_path_globs(self) -> None:
        self.assertTrue(is_ignored("build/out/x.o", ["build/*"]))
        self.assertFalse(is_ignored("src/build/x.o", ["build/*"]))

    def test_directory_globs(self) -> None:
        self.assertTrue(is_ignored("node_modules/a.js", ["node_modules/"]))
        self.assertFalse(is_ignored("node_modules", ["node_modules/"]))
        self.assertTrue(is_ignored("a/b/c.txt", ["a/b/"]))
        self.assertFalse(is_ignored("a/bc.txt", ["a/b/"]))

    def test_case_sensitive_and_empty(self) -> None:
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))
        self.assertFalse(is_ignored("a.pyc", []))

    def test_rejects_bad_globs(self) -> None:
        for ignore in ("*.pyc", [""], ["  "], [None]):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                is_ignored("a", ignore)  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def test_empty(self) -> None:
        index = build_index([])
        self.assertEqual(len(index), 0)
        self.assertEqual(format_index(index), "")
        self.assertEqual(index_digest(index), sha(b""))

    def test_sorts_and_mixes_record_kinds(self) -> None:
        index = build_index([rec("b"), {"path": "a/z", "sha256": B, "size": 1}, rec("a.txt")])
        self.assertEqual(index.paths(), ("a.txt", "a/z", "b"))
        self.assertEqual(index.get("a/z"), rec("a/z", B))
        self.assertIsNone(index.get("missing"))

    def test_order_independent(self) -> None:
        records = [rec("c"), rec("a"), rec("b", B)]
        self.assertEqual(build_index(records), build_index(reversed(records)))
        self.assertEqual(index_digest(build_index(records)), index_digest(build_index(reversed(records))))

    def test_ignore(self) -> None:
        index = build_index([rec("a.py"), rec("a.pyc"), rec(".git/HEAD")], ignore=["*.pyc", ".git/"])
        self.assertEqual(index.paths(), ("a.py",))

    def test_rejects_duplicates_and_malformed(self) -> None:
        cases = [
            [rec("a"), rec("a", B)],
            [{"path": "a"}],
            [42],
            "abc",
            {"path": "a", "sha256": A, "size": 1},
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)  # type: ignore[arg-type]

    def test_duplicate_rejected_even_if_ignored(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([rec("a.pyc"), rec("a.pyc")], ignore=["*.pyc"])

    def test_digest_index_validates_directly(self) -> None:
        for records in ((rec("b"), rec("a")), (rec("a"), rec("a")), [rec("a")], ("a",)):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                DigestIndex(records)  # type: ignore[arg-type]


class TestFormatAndParse(unittest.TestCase):
    def test_canonical_text(self) -> None:
        index = build_index([rec("b c.txt", B, 7, 0o755), rec("a", A, 0, 0o600)])
        self.assertEqual(format_index(index), f"{A} 0600 0 a\n{B} 0755 7 b c.txt\n")

    def test_round_trip(self) -> None:
        index = build_index([rec("x/y", C, 12, 0o4755), rec("z")])
        self.assertEqual(parse_index(format_index(index)), index)

    def test_parse_tolerates_blank_lines_and_order(self) -> None:
        text = f"\n{B} 644 1 b\r\n\n{A} 0644 1 a\n"
        self.assertEqual(parse_index(text).paths(), ("a", "b"))
        self.assertEqual(len(parse_index("")), 0)

    def test_index_digest_is_stable(self) -> None:
        index = build_index([rec("a")])
        self.assertEqual(index_digest(index), sha(format_index(index).encode()))
        self.assertNotEqual(index_digest(index), index_digest(build_index([rec("a", mode=0o755)])))

    def test_parse_rejects_malformed_lines(self) -> None:
        cases = [
            f"{A} 0644 1",
            f"{A} 0644 x a",
            f"{A} 0644 -1 a",
            f"{A} 0844 1 a",
            f"{A} 64 1 a",
            f"{A.upper()} 0644 1 a",
            f"{A}  0644 1 a",
            f"{A} 0644 1 /abs",
            f"{A} 0644 1 a\n{B} 0644 1 a",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_parse_reports_line_number(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "^line 2:"):
            parse_index(f"{A} 0644 1 a\nnot a record\n")

    def test_type_errors(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"x")  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            format_index([rec("a")])  # type: ignore[arg-type]


class TestModeViolations(unittest.TestCase):
    def test_default_allowed(self) -> None:
        self.assertEqual(DEFAULT_ALLOWED_MODES, frozenset({0o644, 0o755}))
        index = build_index([rec("a"), rec("b", mode=0o777), rec("c", mode=0o755), rec("d", mode=0o600)])
        self.assertEqual([r.path for r in mode_violations(index)], ["b", "d"])

    def test_custom_allowed_and_empty_index(self) -> None:
        index = build_index([rec("a"), rec("b", mode=0o600)])
        self.assertEqual(mode_violations(index, [0o644, 0o600]), ())
        self.assertEqual(mode_violations(build_index([])), ())

    def test_rejects_bad_allowed(self) -> None:
        index = build_index([rec("a")])
        for allowed in ([], [-1], [0o10000], ["644"], [True]):
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                mode_violations(index, allowed)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            mode_violations([rec("a")])  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        index = build_index([rec("a")])
        self.assertTrue(diff_indexes(index, index).is_empty)
        self.assertEqual(diff_indexes(build_index([]), build_index([])), IndexDiff())

    def test_added_removed_modified_mode_changed(self) -> None:
        old = build_index([rec("keep"), rec("edit", A), rec("chmod", B), rec("gone", C, 3)])
        new = build_index([rec("keep"), rec("edit", B, 2), rec("chmod", B, mode=0o755), rec("new", C, 9)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (rec("new", C, 9),))
        self.assertEqual(diff.removed, (rec("gone", C, 3),))
        self.assertEqual(diff.modified, (FileChange("edit", rec("edit", A), rec("edit", B, 2)),))
        self.assertEqual(diff.mode_changed, (FileChange("chmod", rec("chmod", B), rec("chmod", B, mode=0o755)),))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_content_and_mode_change_is_modified(self) -> None:
        diff = diff_indexes(build_index([rec("a")]), build_index([rec("a", B, mode=0o755)]))
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(diff.mode_changed, ())

    def test_rename_pairing(self) -> None:
        old = build_index([rec("old.txt", A), rec("other", B)])
        new = build_index([rec("new.txt", A, mode=0o755), rec("other", B)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename(rec("old.txt", A), rec("new.txt", A, mode=0o755)),))
        self.assertTrue(diff.renamed[0].mode_changed)
        self.assertEqual((diff.added, diff.removed), ((), ()))

    def test_rename_pairing_is_deterministic_for_duplicates(self) -> None:
        old = build_index([rec("o2", A), rec("o1", A), rec("o3", A)])
        new = build_index([rec("n2", A), rec("n1", A)])
        diff = diff_indexes(old, new)
        self.assertEqual([(r.old.path, r.new.path) for r in diff.renamed], [("o1", "n1"), ("o2", "n2")])
        self.assertEqual(diff.removed, (rec("o3", A),))
        self.assertEqual(diff.added, ())

    def test_rename_requires_same_size(self) -> None:
        diff = diff_indexes(build_index([rec("a", A, 1)]), build_index([rec("b", A, 2)]))
        self.assertEqual(diff.renamed, ())
        self.assertEqual((len(diff.added), len(diff.removed)), (1, 1))

    def test_pair_renames_disabled(self) -> None:
        diff = diff_indexes(build_index([rec("a")]), build_index([rec("b")]), pair_renames=False)
        self.assertEqual((diff.added, diff.removed, diff.renamed), ((rec("b"),), (rec("a"),), ()))

    def test_rejects_bad_arguments(self) -> None:
        index = build_index([])
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, [])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, index, pair_renames=1)  # type: ignore[arg-type]


class TestIndexDirectory(unittest.TestCase):
    def test_indexes_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "__pycache__").mkdir()
            (root / "pkg" / "mod.py").write_bytes(b"print(1)\n")
            (root / "pkg" / "__pycache__" / "mod.pyc").write_bytes(b"\0")
            (root / "run.sh").write_bytes(b"")
            os.chmod(root / "pkg" / "mod.py", 0o644)
            os.chmod(root / "run.sh", 0o755)
            os.symlink("run.sh", root / "link")
            index = index_directory(root, ignore=["__pycache__/"])
        self.assertEqual(
            index.records,
            (rec("pkg/mod.py", sha(b"print(1)\n"), 9, 0o644), rec("run.sh", sha(b""), 0, 0o755)),
        )

    def test_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(len(index_directory(tmp)), 0)

    def test_rejects_missing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DigestIndexError):
                index_directory(Path(tmp) / "missing")


if __name__ == "__main__":
    unittest.main()
