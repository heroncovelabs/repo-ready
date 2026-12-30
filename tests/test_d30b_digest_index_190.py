import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_190 import (
    DigestIndexError,
    FileEntry,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    index_to_mapping,
)

D1 = hashlib.sha256(b"one").hexdigest()
D2 = hashlib.sha256(b"two").hexdigest()


def entry(path: str, digest: str = D1, mode: int = 0o644) -> FileEntry:
    return FileEntry(path, digest, mode)


class FileEntryValidationTests(unittest.TestCase):
    def test_valid_entry(self) -> None:
        e = entry("a/b.txt")
        self.assertEqual((e.path, e.sha256, e.mode), ("a/b.txt", D1, 0o644))

    def test_rejects_bad_paths(self) -> None:
        for bad in ["", "/abs", "a\\b", "a//b", "./a", "a/../b", "a/", "x\x00y"]:
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                entry(bad)

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(None, D1, 0o644)  # type: ignore[arg-type]

    def test_rejects_bad_digest(self) -> None:
        for bad in ["", "abc", D1.upper(), D1 + "0", 123, None]:
            with self.subTest(digest=bad), self.assertRaises(DigestIndexError):
                FileEntry("a", bad, 0o644)  # type: ignore[arg-type]

    def test_mode_boundaries(self) -> None:
        self.assertEqual(entry("a", mode=0).mode, 0)
        self.assertEqual(entry("a", mode=0o7777).mode, 0o7777)
        for bad in [-1, 0o10000, True, 1.0, "644"]:
            with self.subTest(mode=bad), self.assertRaises(DigestIndexError):
                FileEntry("a", D1, bad)  # type: ignore[arg-type]


class BuildIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"x", mode: int = 0o644) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, mode)
        return path

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), ())

    def test_sorted_with_digests_and_modes(self) -> None:
        self.write("z.txt", b"one", 0o600)
        self.write("sub/a.txt", b"two", 0o755)
        index = build_index(self.root)
        self.assertEqual([e.path for e in index], ["sub/a.txt", "z.txt"])
        self.assertEqual(index[0].sha256, D2)
        self.assertEqual(index[0].mode, 0o755)
        self.assertEqual(index[1].sha256, D1)
        self.assertEqual(index[1].mode, 0o600)

    def test_ignore_by_basename_and_path(self) -> None:
        self.write("keep.py")
        self.write("cache/x.pyc")
        self.write("docs/build/y.txt")
        self.write("note.log")
        index = build_index(self.root, ignore=["*.pyc", "docs/build/*", "*.log"])
        self.assertEqual([e.path for e in index], ["keep.py"])

    def test_ignore_accepts_any_iterable(self) -> None:
        self.write("a.tmp")
        self.write("b.txt")
        index = build_index(self.root, ignore=(p for p in ["*.tmp"]))
        self.assertEqual([e.path for e in index], ["b.txt"])

    def test_skips_symlinks(self) -> None:
        target = self.write("real.txt")
        try:
            os.symlink(target, self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported")
        self.assertEqual([e.path for e in build_index(self.root)], ["real.txt"])

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root_rejected(self) -> None:
        f = self.write("f.txt")
        with self.assertRaises(DigestIndexError):
            build_index(f)

    def test_bad_ignore_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.py")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[None])  # type: ignore[list-item]


class DiffIndexesTests(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_indexes((), ()).identical)
        same = (entry("a"),)
        self.assertTrue(diff_indexes(same, same).identical)

    def test_added_and_removed(self) -> None:
        d = diff_indexes((entry("a", D1),), (entry("b", D2),))
        self.assertEqual(d.removed, ("a",))
        self.assertEqual(d.added, ("b",))
        self.assertFalse(d.identical)

    def test_modified(self) -> None:
        d = diff_indexes((entry("a", D1),), (entry("a", D2),))
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.renamed, ())

    def test_mode_changed(self) -> None:
        d = diff_indexes((entry("a", mode=0o644),), (entry("a", mode=0o755),))
        self.assertEqual(d.mode_changed, ("a",))
        self.assertEqual(d.modified, ())
        self.assertFalse(d.identical)

    def test_rename_pairing(self) -> None:
        d = diff_indexes(
            (entry("old.txt", D1), entry("gone.txt", D2)),
            (entry("new.txt", D1),),
        )
        self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt", D1),))
        self.assertEqual(d.removed, ("gone.txt",))
        self.assertEqual(d.added, ())

    def test_duplicate_digests_pair_in_sorted_order(self) -> None:
        d = diff_indexes(
            (entry("b.txt", D1), entry("a.txt", D1)),
            (entry("y.txt", D1), entry("x.txt", D1)),
        )
        self.assertEqual(
            d.renamed,
            (RenamePair("a.txt", "x.txt", D1), RenamePair("b.txt", "y.txt", D1)),
        )
        self.assertEqual(d.removed, ())
        self.assertEqual(d.added, ())

    def test_extra_added_with_same_digest_stays_added(self) -> None:
        d = diff_indexes((entry("a", D1),), (entry("b", D1), entry("c", D1)))
        self.assertEqual(len(d.renamed), 1)
        self.assertEqual(d.added, ("c",))

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        old = (entry("q", D1), entry("p", D2))
        new = (entry("z", D1), entry("m", D2))
        d1 = diff_indexes(old, new)
        d2 = diff_indexes(tuple(reversed(old)), tuple(reversed(new)))
        self.assertEqual(d1, d2)

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes((entry("a"), entry("a")), ())
        with self.assertRaises(DigestIndexError):
            diff_indexes((), (entry("a"), entry("a", D2)))

    def test_non_entry_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(({"path": "a"},), ())  # type: ignore[arg-type]

    def test_index_to_mapping(self) -> None:
        m = index_to_mapping((entry("a"), entry("b", D2)))
        self.assertEqual(sorted(m), ["a", "b"])
        self.assertEqual(index_to_mapping(()), {})
        with self.assertRaises(DigestIndexError):
            index_to_mapping((entry("a"), entry("a")))

    def test_diff_is_frozen_dataclass(self) -> None:
        d = IndexDiff()
        self.assertTrue(d.identical)
        with self.assertRaises(Exception):
            d.added = ("x",)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
