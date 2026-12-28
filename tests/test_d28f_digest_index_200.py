import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.d28f_digest_index_200 import (
    DigestDiff,
    DigestIndex,
    DigestIndexError,
    FileEntry,
    build_digest_index,
    diff_digest_indexes,
)

A = "a" * 64
B = "b" * 64
C = "c" * 64


def entry(digest: str = A, size: int = 1, executable: bool = False) -> FileEntry:
    return FileEntry(digest=digest, size=size, executable=executable)


class TestFileEntry(unittest.TestCase):
    def test_valid_entry(self) -> None:
        e = FileEntry(digest=A, size=0)
        self.assertEqual((e.digest, e.size, e.executable), (A, 0, False))

    def test_rejects_bad_digest(self) -> None:
        for bad in ("", "A" * 64, "a" * 63, "g" * 64, 123, None):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileEntry(digest=bad, size=1)  # type: ignore[arg-type]

    def test_rejects_bad_size(self) -> None:
        for bad in (-1, True, 1.5, "3"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                FileEntry(digest=A, size=bad)  # type: ignore[arg-type]

    def test_rejects_non_bool_executable(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(digest=A, size=1, executable=1)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            entry().size = 5  # type: ignore[misc]


class TestDigestIndex(unittest.TestCase):
    def test_sorts_paths_and_serialises(self) -> None:
        index = DigestIndex({"b.txt": entry(B, 2), "a/x.py": entry(A, 1, True)})
        self.assertEqual(index.paths(), ["a/x.py", "b.txt"])
        self.assertEqual(len(index), 2)
        self.assertEqual(
            index.to_dict(),
            {
                "a/x.py": {"sha256": A, "size": 1, "executable": True},
                "b.txt": {"sha256": B, "size": 2, "executable": False},
            },
        )
        json.dumps(index.to_dict())

    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(len(index), 0)
        self.assertEqual(index.to_dict(), {})

    def test_rejects_invalid_paths(self) -> None:
        for bad in ("", "   ", "/abs.py", "a\\b.py", "a/../b", "./a", "a//b", 3):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestIndex({bad: entry()})  # type: ignore[dict-item]

    def test_rejects_non_entry_values(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex({"a.py": A})  # type: ignore[dict-item]


class TestBuildDigestIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def test_hashes_files_with_sha256(self) -> None:
        self.write("src/app.py", b"print('hi')\n")
        index = build_digest_index(self.root)
        self.assertEqual(index.paths(), ["src/app.py"])
        expected = hashlib.sha256(b"print('hi')\n").hexdigest()
        self.assertEqual(index.files["src/app.py"], FileEntry(digest=expected, size=12, executable=False))

    def test_known_digest_of_empty_file(self) -> None:
        self.write("empty.txt", b"")
        index = build_digest_index(self.root)
        self.assertEqual(
            index.files["empty.txt"].digest,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )
        self.assertEqual(index.files["empty.txt"].size, 0)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_digest_index(self.root).files, {})

    def test_skips_git_directory_and_ignored_globs(self) -> None:
        self.write(".git/config", b"x")
        self.write("keep.py", b"k")
        self.write("build/out.o", b"o")
        self.write("notes.log", b"l")
        self.write("pkg/cache.pyc", b"c")
        index = build_digest_index(self.root, ignore=["build", "*.log", "*.pyc"])
        self.assertEqual(index.paths(), ["keep.py"])

    def test_ignore_matches_relative_path_glob(self) -> None:
        self.write("docs/a.md", b"a")
        self.write("docs/deep/b.md", b"b")
        self.write("src/c.md", b"c")
        index = build_digest_index(self.root, ignore=["docs/*"])
        self.assertEqual(index.paths(), ["src/c.md"])

    def test_executable_flag_recorded(self) -> None:
        self.write("run.sh", b"#!/bin/sh\n")
        self.write("data.txt", b"d")
        os.chmod(self.root / "run.sh", 0o755)
        os.chmod(self.root / "data.txt", 0o644)
        index = build_digest_index(self.root)
        self.assertTrue(index.files["run.sh"].executable)
        self.assertFalse(index.files["data.txt"].executable)

    def test_is_deterministic(self) -> None:
        for name in ("z.txt", "a.txt", "m/n.txt"):
            self.write(name, name.encode())
        self.assertEqual(build_digest_index(self.root), build_digest_index(self.root))
        self.assertEqual(build_digest_index(self.root).paths(), ["a.txt", "m/n.txt", "z.txt"])

    def test_symlinks_are_not_indexed(self) -> None:
        self.write("real.txt", b"r")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.assertEqual(build_digest_index(self.root).paths(), ["real.txt"])

    def test_rejects_missing_or_file_root(self) -> None:
        self.write("f.txt", b"f")
        for bad in (self.root / "missing", self.root / "f.txt"):
            with self.subTest(bad=str(bad)), self.assertRaises(DigestIndexError):
                build_digest_index(bad)

    def test_rejects_non_path_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_digest_index(42)  # type: ignore[arg-type]

    def test_rejects_malformed_ignore(self) -> None:
        for bad in ("*.py", [""], [" "], [3], 42):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_digest_index(self.root, ignore=bad)  # type: ignore[arg-type]

    def test_none_ignore_is_allowed(self) -> None:
        self.write("a.txt", b"a")
        self.assertEqual(build_digest_index(self.root, ignore=None).paths(), ["a.txt"])


class TestDiffDigestIndexes(unittest.TestCase):
    def test_identical_indexes_are_unchanged(self) -> None:
        index = {"a.py": entry(A)}
        diff = diff_digest_indexes(index, index)
        self.assertEqual(diff, DigestDiff())
        self.assertTrue(diff.unchanged)

    def test_empty_indexes(self) -> None:
        self.assertTrue(diff_digest_indexes({}, {}).unchanged)

    def test_added_and_removed(self) -> None:
        diff = diff_digest_indexes({"gone.py": entry(A)}, {"new.py": entry(B)})
        self.assertEqual(diff.added, ("new.py",))
        self.assertEqual(diff.removed, ("gone.py",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.unchanged)

    def test_modified_content(self) -> None:
        diff = diff_digest_indexes({"a.py": entry(A, 1)}, {"a.py": entry(B, 1)})
        self.assertEqual(diff.modified, ("a.py",))
        self.assertEqual(diff.mode_changed, ())

    def test_mode_changed_only(self) -> None:
        diff = diff_digest_indexes({"a.sh": entry(A, 1, False)}, {"a.sh": entry(A, 1, True)})
        self.assertEqual(diff.mode_changed, ("a.sh",))
        self.assertEqual(diff.modified, ())

    def test_modified_and_mode_change_counts_as_modified(self) -> None:
        diff = diff_digest_indexes({"a": entry(A)}, {"a": entry(B, executable=True)})
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_rename_pairing(self) -> None:
        diff = diff_digest_indexes({"old/name.py": entry(A)}, {"new/name.py": entry(A)})
        self.assertEqual(diff.renamed, (("old/name.py", "new/name.py"),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_requires_identical_digest(self) -> None:
        diff = diff_digest_indexes({"a.py": entry(A)}, {"b.py": entry(B)})
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b.py",))
        self.assertEqual(diff.removed, ("a.py",))

    def test_duplicate_content_pairs_greedily_in_sorted_order(self) -> None:
        old = {"x.txt": entry(A), "y.txt": entry(A)}
        new = {"p.txt": entry(A), "q.txt": entry(A), "r.txt": entry(A)}
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.renamed, (("x.txt", "p.txt"), ("y.txt", "q.txt")))
        self.assertEqual(diff.added, ("r.txt",))
        self.assertEqual(diff.removed, ())

    def test_copy_is_added_not_renamed_when_source_remains(self) -> None:
        diff = diff_digest_indexes({"a.txt": entry(A)}, {"a.txt": entry(A), "b.txt": entry(A)})
        self.assertEqual(diff.added, ("b.txt",))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.modified, ())

    def test_rename_with_executable_change_pairs_by_digest(self) -> None:
        diff = diff_digest_indexes({"a.sh": entry(A, 1, False)}, {"b.sh": entry(A, 1, True)})
        self.assertEqual(diff.renamed, (("a.sh", "b.sh"),))
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_mixed_changes_are_sorted(self) -> None:
        old = {
            "c.py": entry(C),
            "b.py": entry(B),
            "a.py": entry(A),
            "keep.py": entry(C),
        }
        new = {
            "keep.py": entry(C),
            "b.py": entry(A),
            "z.py": entry(B),
            "a2.py": entry(C, executable=True),
        }
        diff = diff_digest_indexes(old, new)
        self.assertEqual(diff.modified, ("b.py",))
        # c.py (digest C) removed and a2.py (digest C) added: a rename.
        self.assertEqual(diff.renamed, (("c.py", "a2.py"),))
        self.assertEqual(diff.added, ("z.py",))
        self.assertEqual(diff.removed, ("a.py",))

    def test_accepts_digest_index_objects(self) -> None:
        old = DigestIndex({"a": entry(A)})
        new = DigestIndex({"a": entry(B)})
        self.assertEqual(diff_digest_indexes(old, new).modified, ("a",))

    def test_rejects_non_mapping_inputs(self) -> None:
        for bad in (None, ["a"], "index"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                diff_digest_indexes(bad, {})  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                diff_digest_indexes({}, bad)  # type: ignore[arg-type]

    def test_diff_is_frozen(self) -> None:
        diff = diff_digest_indexes({}, {"a": entry()})
        with self.assertRaises(FrozenInstanceError):
            diff.added = ()  # type: ignore[misc]


class TestBuildAndDiffEndToEnd(unittest.TestCase):
    def test_rename_detected_on_real_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "old.txt").write_bytes(b"same content")
            before = build_digest_index(root)
            (root / "old.txt").rename(root / "new.txt")
            after = build_digest_index(root)
            diff = diff_digest_indexes(before, after)
            self.assertEqual(diff.renamed, (("old.txt", "new.txt"),))
            self.assertEqual(diff.added, ())
            self.assertEqual(diff.removed, ())


if __name__ == "__main__":
    unittest.main()
