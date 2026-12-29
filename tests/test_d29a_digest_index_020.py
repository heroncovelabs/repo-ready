import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_020 import (
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    hash_file,
)

H_A = hashlib.sha256(b"alpha").hexdigest()
H_B = hashlib.sha256(b"beta").hexdigest()
H_C = hashlib.sha256(b"gamma").hexdigest()


def entry(path: str, sha: str = H_A, executable: bool = False) -> FileEntry:
    return FileEntry(path=path, sha256=sha, executable=executable)


class TestFileEntry(unittest.TestCase):
    def test_valid_entry(self) -> None:
        e = entry("src/a.py")
        self.assertEqual((e.path, e.sha256, e.executable), ("src/a.py", H_A, False))

    def test_rejects_bad_paths(self) -> None:
        for bad in ("", "/abs.py", "a\\b.py", "a/../b", "a//b", "./a", "a\x00b", 3):
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                entry(bad)

    def test_rejects_bad_digest(self) -> None:
        for bad in ("", "abc", H_A.upper(), "g" * 64, H_A + "0", None):
            with self.subTest(sha=bad), self.assertRaises(DigestIndexError):
                FileEntry(path="a", sha256=bad)  # type: ignore[arg-type]

    def test_rejects_non_bool_executable(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(path="a", sha256=H_A, executable=1)  # type: ignore[arg-type]


class TestDigestIndex(unittest.TestCase):
    def test_sorted_and_lookup(self) -> None:
        index = DigestIndex((entry("z.txt"), entry("a.txt", H_B)))
        self.assertEqual([e.path for e in index.entries], ["a.txt", "z.txt"])
        self.assertEqual(len(index), 2)
        self.assertEqual(index.get("a.txt").sha256, H_B)
        self.assertIsNone(index.get("missing"))

    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(len(index), 0)
        self.assertEqual(index.to_dict(), {})

    def test_to_dict(self) -> None:
        index = DigestIndex((entry("b", H_B, True), entry("a", H_A)))
        self.assertEqual(
            index.to_dict(),
            {"a": {"sha256": H_A, "executable": False}, "b": {"sha256": H_B, "executable": True}},
        )

    def test_rejects_duplicates_and_non_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", H_B)))
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]


class TestHashFile(unittest.TestCase):
    def test_known_digest_and_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f"
            p.write_bytes(b"alpha")
            self.assertEqual(hash_file(p), H_A)
            p.write_bytes(b"")
            self.assertEqual(hash_file(p), hashlib.sha256(b"").hexdigest())


class TestBuildIndex(unittest.TestCase):
    def make_tree(self, files: dict[str, bytes]) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for rel, data in files.items():
            target = Path(tmp.name) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return tmp.name

    def test_indexes_nested_files_with_posix_paths(self) -> None:
        root = self.make_tree({"b/two.txt": b"beta", "a.txt": b"alpha"})
        index = build_index(root)
        self.assertEqual(index.to_dict(), {
            "a.txt": {"sha256": H_A, "executable": False},
            "b/two.txt": {"sha256": H_B, "executable": False},
        })

    def test_empty_directory(self) -> None:
        root = self.make_tree({})
        self.assertEqual(len(build_index(root)), 0)

    def test_ignore_globs_match_names_and_paths(self) -> None:
        root = self.make_tree({"keep.py": b"alpha", "x.log": b"beta", "sub/y.log": b"gamma", "sub/z.py": b"alpha"})
        index = build_index(root, ["*.log"])
        self.assertEqual([e.path for e in index.entries], ["keep.py", "sub/z.py"])
        index = build_index(root, ["sub/*"])
        self.assertEqual([e.path for e in index.entries], ["keep.py", "x.log"])

    def test_executable_bit_detected(self) -> None:
        root = self.make_tree({"run.sh": b"alpha", "plain.txt": b"beta"})
        os.chmod(Path(root) / "run.sh", 0o755)
        os.chmod(Path(root) / "plain.txt", 0o644)
        index = build_index(root)
        self.assertTrue(index.get("run.sh").executable)
        self.assertFalse(index.get("plain.txt").executable)

    def test_rejects_missing_root_and_bad_globs(self) -> None:
        root = self.make_tree({"a": b"alpha"})
        with self.assertRaises(DigestIndexError):
            build_index(str(Path(root) / "nope"))
        with self.assertRaises(DigestIndexError):
            build_index(root, "*.py")
        for bad in ([""], ["  "], [3]):
            with self.subTest(globs=bad), self.assertRaises(DigestIndexError):
                build_index(root, bad)


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_empty(self) -> None:
        index = DigestIndex((entry("a"),))
        diff = diff_indexes(index, index)
        self.assertTrue(diff.is_empty)
        self.assertIsInstance(diff, IndexDiff)

    def test_empty_inputs(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)

    def test_added_and_removed(self) -> None:
        old = DigestIndex((entry("gone", H_A),))
        new = DigestIndex((entry("fresh", H_B),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("fresh",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())

    def test_modified_content(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a", H_A),)), DigestIndex((entry("a", H_B),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_mode_change_only(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a"),)), DigestIndex((entry("a", executable=True),)))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.is_empty)

    def test_content_and_mode_change_reports_modified_only(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a", H_A),)), DigestIndex((entry("a", H_B, True),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_rename_pairing(self) -> None:
        old = DigestIndex((entry("old/name.py", H_A),))
        new = DigestIndex((entry("new/name.py", H_A),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.py", "new/name.py", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_only_diff_is_not_empty(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a", H_A),)), DigestIndex((entry("b", H_A),)))
        self.assertFalse(diff.is_empty)
        self.assertEqual(diff.renamed, (RenamePair("a", "b", H_A),))

    def test_rename_with_duplicate_digests_is_deterministic(self) -> None:
        old = DigestIndex((entry("x1", H_A), entry("x2", H_A)))
        new = DigestIndex((entry("y1", H_A),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("x1", "y1", H_A),))
        self.assertEqual(diff.removed, ("x2",))
        self.assertEqual(diff.added, ())

    def test_unpaired_digest_stays_added_or_removed(self) -> None:
        old = DigestIndex((entry("a", H_A),))
        new = DigestIndex((entry("b", H_B),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual((diff.removed, diff.added), (("a",), ("b",)))

    def test_mixed_changes_are_sorted(self) -> None:
        old = DigestIndex((entry("keep", H_A), entry("mod", H_A), entry("zz", H_C), entry("old", H_B)))
        new = DigestIndex((entry("keep", H_A), entry("mod", H_B), entry("new", H_C), entry("yy", H_B, True)))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ("mod",))
        self.assertEqual(
            diff.renamed,
            (RenamePair("old", "yy", H_B), RenamePair("zz", "new", H_C)),
        )
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.mode_changed, ())

    def test_rejects_non_index_inputs(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes({}, DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]


class TestEndToEnd(unittest.TestCase):
    def test_build_and_diff_real_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "a.txt").write_bytes(b"alpha")
            (base / "b.txt").write_bytes(b"beta")
            (base / "cache.pyc").write_bytes(b"junk")
            before = build_index(tmp, ["*.pyc"])
            (base / "a.txt").unlink()
            (base / "renamed.txt").write_bytes(b"alpha")
            (base / "b.txt").write_bytes(b"changed")
            after = build_index(tmp, ["*.pyc"])
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (RenamePair("a.txt", "renamed.txt", H_A),))
        self.assertEqual(diff.modified, ("b.txt",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())


if __name__ == "__main__":
    unittest.main()
