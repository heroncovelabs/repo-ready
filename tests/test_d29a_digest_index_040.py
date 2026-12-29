import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_040 import (
    DigestIndex,
    FileEntry,
    RenamePair,
    build_index,
    diff_indexes,
    index_from_records,
)

H1 = hashlib.sha256(b"one").hexdigest()
H2 = hashlib.sha256(b"two").hexdigest()
H3 = hashlib.sha256(b"three").hexdigest()


def entry(path: str, digest: str = H1, mode: int = 0o644) -> FileEntry:
    return FileEntry(path, digest, mode)


class TestFileEntry(unittest.TestCase):
    def test_valid_entry(self) -> None:
        e = entry("a/b.txt", H1, 0o755)
        self.assertEqual((e.path, e.sha256, e.mode), ("a/b.txt", H1, 0o755))

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(1, H1, 0o644)  # type: ignore[arg-type]

    def test_rejects_bad_path_values(self) -> None:
        for bad in ["", "/abs", "a\\b", "a//b", "a/./b", "a/../b", "a\x00b", "a/"]:
            with self.subTest(path=bad), self.assertRaises(ValueError):
                FileEntry(bad, H1, 0o644)

    def test_rejects_non_str_digest(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", None, 0o644)  # type: ignore[arg-type]

    def test_rejects_bad_digest_values(self) -> None:
        for bad in ["", H1.upper(), H1[:-1], H1 + "0", "z" * 64]:
            with self.subTest(digest=bad), self.assertRaises(ValueError):
                FileEntry("a", bad, 0o644)

    def test_rejects_bad_modes(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry("a", H1, "644")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileEntry("a", H1, True)  # type: ignore[arg-type]
        for bad in [-1, 0o10000]:
            with self.subTest(mode=bad), self.assertRaises(ValueError):
                FileEntry("a", H1, bad)

    def test_mode_boundaries(self) -> None:
        self.assertEqual(FileEntry("a", H1, 0).mode, 0)
        self.assertEqual(FileEntry("a", H1, 0o7777).mode, 0o7777)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        idx = DigestIndex(())
        self.assertEqual(len(idx), 0)
        self.assertIsNone(idx.get("x"))

    def test_entries_sorted_by_path(self) -> None:
        idx = DigestIndex([entry("b"), entry("a"), entry("a/z")])
        self.assertEqual([e.path for e in idx.entries], ["a", "a/z", "b"])
        self.assertEqual(idx.entries, DigestIndex(idx.entries).entries)

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DigestIndex([entry("a"), entry("a", H2)])

    def test_non_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([("a", H1, 0o644)])  # type: ignore[list-item]

    def test_get(self) -> None:
        idx = DigestIndex([entry("a"), entry("b", H2)])
        self.assertEqual(idx.get("b"), entry("b", H2))
        self.assertIsNone(idx.get("c"))
        with self.assertRaises(ValueError):
            idx.get("../a")


class TestIndexFromRecords(unittest.TestCase):
    def test_builds_sorted_index(self) -> None:
        idx = index_from_records(
            [
                {"path": "b", "sha256": H2, "mode": 0o644},
                {"path": "a", "sha256": H1, "mode": 0o755},
            ]
        )
        self.assertEqual([e.path for e in idx.entries], ["a", "b"])

    def test_empty_records(self) -> None:
        self.assertEqual(len(index_from_records([])), 0)

    def test_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            index_from_records("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            index_from_records({"path": "a"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            index_from_records([["a", H1, 0o644]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            index_from_records([{"path": "a", "sha256": H1}])
        with self.assertRaises(ValueError):
            index_from_records([{"path": "a", "sha256": "nope", "mode": 0o644}])
        with self.assertRaises(ValueError):
            index_from_records(
                [{"path": "a", "sha256": H1, "mode": 1}, {"path": "a", "sha256": H2, "mode": 1}]
            )


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        os.chmod(target, mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(len(build_index(self.root)), 0)

    def test_indexes_files_with_sha256_and_mode(self) -> None:
        self.write("src/app.py", b"one", 0o755)
        self.write("README.md", b"two", 0o644)
        idx = build_index(str(self.root))
        self.assertEqual(
            idx.entries,
            (
                FileEntry("README.md", H2, 0o644),
                FileEntry("src/app.py", H1, 0o755),
            ),
        )

    def test_accepts_pathlike_root(self) -> None:
        self.write("a", b"one")
        self.assertEqual(build_index(self.root).get("a"), entry("a"))

    def test_empty_file_digest(self) -> None:
        self.write("empty", b"")
        self.assertEqual(
            build_index(self.root).get("empty").sha256,
            hashlib.sha256(b"").hexdigest(),
        )

    def test_large_file_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 5)
        self.write("big", data)
        self.assertEqual(
            build_index(self.root).get("big").sha256, hashlib.sha256(data).hexdigest()
        )

    def test_ignore_globs_on_name_and_relative_path(self) -> None:
        self.write("keep.py", b"one")
        self.write("skip.pyc", b"two")
        self.write("pkg/mod.pyc", b"two")
        self.write("docs/guide.md", b"three")
        idx = build_index(self.root, ignore=["*.pyc", "docs/*.md"])
        self.assertEqual([e.path for e in idx.entries], ["keep.py"])

    def test_ignore_prunes_directories(self) -> None:
        self.write("node_modules/lib/x.js", b"one")
        self.write("app.js", b"two")
        idx = build_index(self.root, ignore=["node_modules"])
        self.assertEqual([e.path for e in idx.entries], ["app.js"])

    def test_ignore_matching_is_case_sensitive(self) -> None:
        self.write("README.md", b"one")
        self.assertEqual(len(build_index(self.root, ignore=["readme.md"])), 1)

    def test_empty_ignore_patterns_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.py")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            build_index(self.root, ignore=["  "])

    def test_symlinks_are_not_indexed(self) -> None:
        self.write("real.txt", b"one")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported")
        self.assertEqual([e.path for e in build_index(self.root).entries], ["real.txt"])

    def test_missing_root(self) -> None:
        with self.assertRaises(FileNotFoundError):
            build_index(self.root / "missing")

    def test_root_is_file(self) -> None:
        self.write("f", b"one")
        with self.assertRaises(NotADirectoryError):
            build_index(self.root / "f")

    def test_invalid_root_type(self) -> None:
        with self.assertRaises(TypeError):
            build_index(None)  # type: ignore[arg-type]

    def test_build_is_deterministic(self) -> None:
        for i in range(5):
            self.write(f"d{i % 2}/f{i}.txt", str(i).encode())
        self.assertEqual(build_index(self.root), build_index(self.root))


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self) -> None:
        idx = DigestIndex([entry("a"), entry("b", H2)])
        diff = diff_indexes(idx, idx)
        self.assertTrue(diff.is_clean)

    def test_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(()), DigestIndex(())).is_clean)

    def test_added_and_removed(self) -> None:
        old = DigestIndex([entry("a"), entry("b", H2)])
        new = DigestIndex([entry("b", H2), entry("c", H3)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.removed, ("a",))
        self.assertEqual(diff.added, ("c",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.is_clean)

    def test_modified_content(self) -> None:
        diff = diff_indexes(DigestIndex([entry("a")]), DigestIndex([entry("a", H2)]))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.renamed, ())

    def test_mode_change_detected_by_default(self) -> None:
        old = DigestIndex([entry("run.sh", H1, 0o644)])
        new = DigestIndex([entry("run.sh", H1, 0o755)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, ("run.sh",))
        self.assertEqual(diff.modified, ())

    def test_mode_check_can_be_disabled(self) -> None:
        old = DigestIndex([entry("run.sh", H1, 0o644)])
        new = DigestIndex([entry("run.sh", H1, 0o755)])
        self.assertTrue(diff_indexes(old, new, check_mode=False).is_clean)

    def test_content_and_mode_change_together(self) -> None:
        diff = diff_indexes(
            DigestIndex([entry("a", H1, 0o644)]), DigestIndex([entry("a", H2, 0o600)])
        )
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_is_paired(self) -> None:
        old = DigestIndex([entry("old.py", H1)])
        new = DigestIndex([entry("new/new.py", H1)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old.py", "new/new.py", H1),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_modified_content_is_not_paired(self) -> None:
        diff = diff_indexes(DigestIndex([entry("a", H1)]), DigestIndex([entry("b", H2)]))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_duplicate_digests_pair_in_sorted_order(self) -> None:
        old = DigestIndex([entry("z", H1), entry("a", H1)])
        new = DigestIndex([entry("y", H1), entry("b", H1), entry("c", H1)])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a", "b", H1), RenamePair("z", "c", H1)),
        )
        self.assertEqual(diff.added, ("y",))
        self.assertEqual(diff.removed, ())

    def test_empty_files_pair_deterministically(self) -> None:
        empty = hashlib.sha256(b"").hexdigest()
        old = DigestIndex([entry("e1", empty)])
        new = DigestIndex([entry("e2", empty)])
        self.assertEqual(diff_indexes(old, new).renamed, (RenamePair("e1", "e2", empty),))

    def test_diff_against_empty_index(self) -> None:
        diff = diff_indexes(DigestIndex(()), DigestIndex([entry("b"), entry("a", H2)]))
        self.assertEqual(diff.added, ("a", "b"))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], DigestIndex(()))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(()), None)  # type: ignore[arg-type]

    def test_end_to_end_directory_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"one")
            (root / "b.txt").write_bytes(b"two")
            os.chmod(root / "b.txt", 0o644)
            before = build_index(root)
            (root / "a.txt").rename(root / "moved.txt")
            os.chmod(root / "b.txt", 0o755)
            after = build_index(root)
            diff = diff_indexes(before, after)
            self.assertEqual(diff.renamed, (RenamePair("a.txt", "moved.txt", H1),))
            self.assertEqual(diff.mode_changed, ("b.txt",))
            self.assertTrue(stat.S_IMODE(os.stat(root / "b.txt").st_mode) == 0o755)


if __name__ == "__main__":
    unittest.main()
