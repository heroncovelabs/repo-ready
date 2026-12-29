import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_200 import (
    DEFAULT_MODE,
    DigestIndex,
    FileEntry,
    IndexDiff,
    RenamePair,
    canonical_text,
    diff_indexes,
    index_digest,
    index_directory,
    index_from_mapping,
    is_ignored,
)

SHA_A = hashlib.sha256(b"a").hexdigest()
SHA_B = hashlib.sha256(b"b").hexdigest()


def entry(path: str, sha: str = SHA_A, mode: int = DEFAULT_MODE) -> FileEntry:
    return FileEntry(path, sha, mode)


def index(*entries: FileEntry) -> DigestIndex:
    return DigestIndex(tuple(sorted(entries, key=lambda e: e.path)))


class TestFileEntry(unittest.TestCase):
    def test_valid_entry(self) -> None:
        e = FileEntry("src/a.py", SHA_A, 0o755)
        self.assertEqual((e.path, e.sha256, e.mode), ("src/a.py", SHA_A, 0o755))

    def test_default_mode(self) -> None:
        self.assertEqual(FileEntry("a", SHA_A).mode, 0o644)

    def test_mode_boundaries(self) -> None:
        self.assertEqual(FileEntry("a", SHA_A, 0).mode, 0)
        self.assertEqual(FileEntry("a", SHA_A, 0o7777).mode, 0o7777)

    def test_rejects_bad_paths(self) -> None:
        for bad in ["", "/abs", "a//b", "./a", "a/../b", "a/", "a\\b", "a\x00b"]:
            with self.subTest(path=bad), self.assertRaises(ValueError):
                FileEntry(bad, SHA_A)

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            FileEntry(None, SHA_A)  # type: ignore[arg-type]

    def test_rejects_bad_sha(self) -> None:
        for bad in ["", "abc", SHA_A.upper(), SHA_A + "0", "g" * 64]:
            with self.subTest(sha=bad), self.assertRaises(ValueError):
                FileEntry("a", bad)
        with self.assertRaises(ValueError):
            FileEntry("a", None)  # type: ignore[arg-type]

    def test_rejects_bad_mode(self) -> None:
        with self.assertRaises(ValueError):
            FileEntry("a", SHA_A, -1)
        with self.assertRaises(ValueError):
            FileEntry("a", SHA_A, 0o10000)
        with self.assertRaises(TypeError):
            FileEntry("a", SHA_A, True)
        with self.assertRaises(TypeError):
            FileEntry("a", SHA_A, "644")  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        e = FileEntry("a", SHA_A)
        with self.assertRaises(Exception):
            e.path = "b"  # type: ignore[misc]


class TestIgnore(unittest.TestCase):
    def test_no_patterns_ignores_nothing(self) -> None:
        self.assertFalse(is_ignored("a.py", []))

    def test_name_pattern_matches_nested_file(self) -> None:
        self.assertTrue(is_ignored("pkg/mod.pyc", ["*.pyc"]))
        self.assertFalse(is_ignored("pkg/mod.py", ["*.pyc"]))

    def test_full_path_pattern(self) -> None:
        self.assertTrue(is_ignored("build/out/x.bin", ["build/*"]))
        self.assertFalse(is_ignored("src/build.py", ["build/*"]))

    def test_slash_pattern_does_not_match_basename_only(self) -> None:
        self.assertFalse(is_ignored("a/x.log", ["docs/*.log"]))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored("a", [1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            is_ignored("a", [""])
        with self.assertRaises(ValueError):
            is_ignored("/a", ["*"])


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(DigestIndex().entries, ())

    def test_rejects_unsorted(self) -> None:
        with self.assertRaises(ValueError):
            DigestIndex((entry("b"), entry("a")))

    def test_rejects_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            DigestIndex((entry("a"), entry("a")))

    def test_rejects_non_tuple_and_wrong_items(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex(("a",))  # type: ignore[arg-type]

    def test_get(self) -> None:
        idx = index(entry("a"), entry("b", SHA_B))
        self.assertEqual(idx.get("b"), entry("b", SHA_B))
        self.assertIsNone(idx.get("c"))
        with self.assertRaises(ValueError):
            idx.get("../a")


class TestIndexFromMapping(unittest.TestCase):
    def test_empty_mapping(self) -> None:
        self.assertEqual(index_from_mapping({}).entries, ())

    def test_sorted_and_hashed(self) -> None:
        idx = index_from_mapping({"z.txt": b"a", "a.txt": b"b"})
        self.assertEqual([e.path for e in idx.entries], ["a.txt", "z.txt"])
        self.assertEqual(idx.entries[0].sha256, SHA_B)
        self.assertEqual(idx.entries[1].sha256, SHA_A)

    def test_modes_and_default(self) -> None:
        idx = index_from_mapping({"a": b"x", "b": b"y"}, modes={"b": 0o755})
        self.assertEqual(idx.get("a").mode, DEFAULT_MODE)  # type: ignore[union-attr]
        self.assertEqual(idx.get("b").mode, 0o755)  # type: ignore[union-attr]

    def test_ignore_globs(self) -> None:
        idx = index_from_mapping({"a.log": b"x", "b.py": b"y"}, ignore=["*.log"])
        self.assertEqual([e.path for e in idx.entries], ["b.py"])

    def test_empty_content_is_valid(self) -> None:
        idx = index_from_mapping({"empty": b""})
        self.assertEqual(idx.entries[0].sha256, hashlib.sha256(b"").hexdigest())

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            index_from_mapping([("a", b"")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            index_from_mapping({"a": "text"})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            index_from_mapping({"../a": b""})
        with self.assertRaises(ValueError):
            index_from_mapping({"a": b""}, modes={"missing": 0o644})
        with self.assertRaises(ValueError):
            index_from_mapping({"a": b""}, modes={"a": 0o10000})
        with self.assertRaises(TypeError):
            index_from_mapping({"a": b""}, modes=[("a", 0o644)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            index_from_mapping({"a": b""}, ignore="*.log")  # type: ignore[arg-type]


class TestIndexDirectory(unittest.TestCase):
    def test_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(index_directory(tmp).entries, ())

    def test_walks_nested_files_with_posix_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sub").mkdir()
            (root / "sub" / "b.txt").write_bytes(b"b")
            (root / "a.txt").write_bytes(b"a")
            idx = index_directory(root)
            self.assertEqual([e.path for e in idx.entries], ["a.txt", "sub/b.txt"])
            self.assertEqual(idx.entries[0].sha256, SHA_A)

    def test_ignore_and_mode_capture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run.sh").write_bytes(b"a")
            (root / "x.pyc").write_bytes(b"b")
            os.chmod(root / "run.sh", 0o755)
            idx = index_directory(root, ignore=["*.pyc"])
            self.assertEqual([e.path for e in idx.entries], ["run.sh"])
            self.assertEqual(idx.entries[0].mode, 0o755)

    def test_skips_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "real.txt").write_bytes(b"a")
            try:
                os.symlink(root / "real.txt", root / "link.txt")
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unsupported")
            self.assertEqual([e.path for e in index_directory(root).entries], ["real.txt"])

    def test_rejects_missing_or_file_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "f"
            f.write_bytes(b"")
            with self.assertRaises(NotADirectoryError):
                index_directory(f)
            with self.assertRaises(NotADirectoryError):
                index_directory(Path(tmp) / "missing")

    def test_rejects_bad_ignore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                index_directory(tmp, ignore=[""])


class TestCanonical(unittest.TestCase):
    def test_canonical_text(self) -> None:
        idx = index(entry("a", SHA_A, 0o755), entry("b", SHA_B))
        self.assertEqual(
            canonical_text(idx),
            f"0755 {SHA_A} a\n0644 {SHA_B} b\n",
        )

    def test_empty_canonical_text(self) -> None:
        self.assertEqual(canonical_text(DigestIndex()), "")

    def test_digest_is_stable_and_sensitive(self) -> None:
        one = index(entry("a"))
        self.assertEqual(index_digest(one), index_digest(index(entry("a"))))
        self.assertNotEqual(index_digest(one), index_digest(index(entry("a", mode=0o600))))
        self.assertEqual(len(index_digest(DigestIndex())), 64)

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            canonical_text([])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            index_digest(None)  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_empty(self) -> None:
        idx = index(entry("a"), entry("b", SHA_B))
        self.assertTrue(diff_indexes(idx, idx).is_empty)

    def test_empty_indexes(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)

    def test_added_and_removed(self) -> None:
        d = diff_indexes(index(entry("a")), index(entry("b", SHA_B)))
        self.assertEqual(d.removed, ("a",))
        self.assertEqual(d.added, ("b",))
        self.assertEqual(d.renamed, ())

    def test_modified_content(self) -> None:
        d = diff_indexes(index(entry("a")), index(entry("a", SHA_B)))
        self.assertEqual(d.modified, ("a",))
        self.assertFalse(d.is_empty)

    def test_mode_change_reported_when_checked(self) -> None:
        d = diff_indexes(index(entry("a")), index(entry("a", mode=0o755)))
        self.assertEqual(d.mode_changed, ("a",))
        self.assertEqual(d.modified, ())

    def test_mode_change_ignored_when_unchecked(self) -> None:
        d = diff_indexes(index(entry("a")), index(entry("a", mode=0o755)), check_mode=False)
        self.assertTrue(d.is_empty)

    def test_rename_pairing(self) -> None:
        old = index(entry("old.txt"))
        new = index(entry("new.txt"))
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt", SHA_A),))
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ())

    def test_rename_requires_same_mode_when_checked(self) -> None:
        old = index(entry("old", mode=0o644))
        new = index(entry("new", mode=0o755))
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.added, ("new",))
        self.assertEqual(d.removed, ("old",))
        d2 = diff_indexes(old, new, check_mode=False)
        self.assertEqual(d2.renamed, (RenamePair("old", "new", SHA_A),))

    def test_duplicate_content_pairs_deterministically(self) -> None:
        old = index(entry("a"), entry("b"))
        new = index(entry("x"), entry("y"), entry("z"))
        d = diff_indexes(old, new)
        self.assertEqual(
            d.renamed,
            (RenamePair("a", "x", SHA_A), RenamePair("b", "y", SHA_A)),
        )
        self.assertEqual(d.added, ("z",))
        self.assertEqual(d.removed, ())

    def test_removed_and_added_same_path_not_rename(self) -> None:
        d = diff_indexes(index(entry("a")), index(entry("a", SHA_B)))
        self.assertEqual(d.renamed, ())

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(None, DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), [])  # type: ignore[arg-type]

    def test_result_type(self) -> None:
        self.assertIsInstance(diff_indexes(DigestIndex(), DigestIndex()), IndexDiff)


class TestEndToEnd(unittest.TestCase):
    def test_directory_snapshot_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "keep.txt").write_bytes(b"same")
            (root / "old.txt").write_bytes(b"moved")
            before = index_directory(root)
            (root / "old.txt").rename(root / "new.txt")
            (root / "keep.txt").write_bytes(b"changed")
            after = index_directory(root)
            d = diff_indexes(before, after)
            self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt", hashlib.sha256(b"moved").hexdigest()),))
            self.assertEqual(d.modified, ("keep.txt",))
            self.assertEqual(d.added, ())
            self.assertEqual(d.removed, ())


if __name__ == "__main__":
    unittest.main()
