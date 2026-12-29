import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_150 import (
    DigestIndex,
    DigestIndexError,
    FileDigest,
    IndexDiff,
    build_index,
    diff_indexes,
)

HELLO = hashlib.sha256(b"hello").hexdigest()
WORLD = hashlib.sha256(b"world").hexdigest()
EMPTY = hashlib.sha256(b"").hexdigest()


def fd(path: str, sha: str = HELLO, mode: int = 0o644, size: int = 5) -> FileDigest:
    return FileDigest(path, sha, mode, size)


class FileDigestTests(unittest.TestCase):
    def test_valid_record(self) -> None:
        entry = fd("a/b.txt")
        self.assertEqual(entry.path, "a/b.txt")
        self.assertEqual(entry.mode, 0o644)

    def test_boundary_values_accepted(self) -> None:
        self.assertEqual(fd("x", mode=0).mode, 0)
        self.assertEqual(fd("x", mode=0o777).mode, 0o777)
        self.assertEqual(fd("x", size=0).size, 0)

    def test_invalid_paths_rejected(self) -> None:
        for bad in ["", "/abs", "a//b", "a/", "./a", "a/../b", "a\\b", "a\nb", "a\x00b", "a\x7fb"]:
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                fd(bad)

    def test_non_str_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileDigest(None, HELLO, 0o644, 5)  # type: ignore[arg-type]

    def test_invalid_sha_rejected(self) -> None:
        for bad in [HELLO[:-1], HELLO.upper(), "z" * 64, "", None, 123]:
            with self.subTest(sha=bad), self.assertRaises(DigestIndexError):
                FileDigest("x", bad, 0o644, 5)  # type: ignore[arg-type]

    def test_invalid_mode_rejected(self) -> None:
        for bad in [-1, 0o1000, True, 1.0, "644"]:
            with self.subTest(mode=bad), self.assertRaises(DigestIndexError):
                FileDigest("x", HELLO, bad, 5)  # type: ignore[arg-type]

    def test_invalid_size_rejected(self) -> None:
        for bad in [-1, True, 1.5, None]:
            with self.subTest(size=bad), self.assertRaises(DigestIndexError):
                FileDigest("x", HELLO, 0o644, bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DigestIndexError, ValueError))


class DigestIndexTests(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(index.entries, ())
        self.assertEqual(index.to_lines(), ())
        self.assertEqual(index.digest(), EMPTY)

    def test_entries_sorted_by_path(self) -> None:
        index = DigestIndex([fd("b"), fd("a"), fd("a/z")])
        self.assertEqual([e.path for e in index.entries], ["a", "a/z", "b"])

    def test_list_and_tuple_accepted(self) -> None:
        self.assertEqual(DigestIndex((fd("a"),)), DigestIndex([fd("a")]))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((fd("a"), fd("a", sha=WORLD)))

    def test_non_sequence_entries_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex("abc")  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex(None)  # type: ignore[arg-type]

    def test_non_filedigest_entry_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(({"path": "a"},))  # type: ignore[arg-type]

    def test_canonical_lines_format(self) -> None:
        index = DigestIndex((fd("b", mode=0o755, size=7), fd("a")))
        self.assertEqual(
            index.to_lines(),
            (f"{HELLO}  0644  5  a", f"{HELLO}  0755  7  b"),
        )

    def test_digest_is_order_independent_and_sensitive(self) -> None:
        one = DigestIndex((fd("a"), fd("b", sha=WORLD)))
        two = DigestIndex((fd("b", sha=WORLD), fd("a")))
        self.assertEqual(one.digest(), two.digest())
        self.assertNotEqual(one.digest(), DigestIndex((fd("a"),)).digest())
        self.assertNotEqual(one.digest(), DigestIndex((fd("a", mode=0o600), fd("b", sha=WORLD))).digest())


class BuildIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"hello", mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root).entries, ())

    def test_indexes_nested_files_with_digest_and_size(self) -> None:
        self.write("top.txt", b"hello")
        self.write("sub/deep/world.txt", b"world")
        index = build_index(self.root)
        self.assertEqual(
            [(e.path, e.sha256, e.size) for e in index.entries],
            [("sub/deep/world.txt", WORLD, 5), ("top.txt", HELLO, 5)],
        )

    def test_mode_bits_recorded(self) -> None:
        self.write("run.sh", mode=0o755)
        self.write("data.txt", mode=0o600)
        modes = {e.path: e.mode for e in build_index(self.root).entries}
        self.assertEqual(modes, {"run.sh": 0o755, "data.txt": 0o600})

    def test_ignore_by_basename_and_path_glob(self) -> None:
        self.write("keep.py")
        self.write("cache.pyc")
        self.write("pkg/mod.pyc")
        self.write("build/out.bin")
        index = build_index(self.root, ignore=["*.pyc", "build/*"])
        self.assertEqual([e.path for e in index.entries], ["keep.py"])

    def test_ignore_accepts_generator(self) -> None:
        self.write("a.log")
        self.write("b.txt")
        index = build_index(self.root, (p for p in ["*.log"]))
        self.assertEqual([e.path for e in index.entries], ["b.txt"])

    def test_symlinks_are_skipped(self) -> None:
        self.write("real.txt")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported")
        self.assertEqual([e.path for e in build_index(self.root).entries], ["real.txt"])

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root_rejected(self) -> None:
        path = self.write("f.txt")
        with self.assertRaises(DigestIndexError):
            build_index(path)

    def test_invalid_root_type_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(42)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            build_index(None)  # type: ignore[arg-type]

    def test_ignore_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, "*.pyc")

    def test_ignore_non_iterable_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, 5)  # type: ignore[arg-type]

    def test_invalid_ignore_glob_rejected(self) -> None:
        for bad in ["", None, 3, "a\x00b"]:
            with self.subTest(glob=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, [bad])  # type: ignore[list-item]

    def test_accepts_str_root(self) -> None:
        self.write("x.txt")
        self.assertEqual(len(build_index(str(self.root)).entries), 1)


class DiffIndexesTests(unittest.TestCase):
    def test_identical_indexes_give_empty_diff(self) -> None:
        index = DigestIndex((fd("a"), fd("b", sha=WORLD)))
        diff = diff_indexes(index, index)
        self.assertEqual(diff, IndexDiff())
        self.assertTrue(diff.is_empty)

    def test_both_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)

    def test_added_and_removed(self) -> None:
        old = DigestIndex((fd("gone", sha=WORLD),))
        new = DigestIndex((fd("new", sha=HELLO),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_modified_content(self) -> None:
        diff = diff_indexes(DigestIndex((fd("a"),)), DigestIndex((fd("a", sha=WORLD),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_mode_changed(self) -> None:
        diff = diff_indexes(DigestIndex((fd("a"),)), DigestIndex((fd("a", mode=0o755),)))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())

    def test_content_and_mode_changed_reports_both(self) -> None:
        diff = diff_indexes(DigestIndex((fd("a"),)), DigestIndex((fd("a", sha=WORLD, mode=0o600),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_detected_by_digest(self) -> None:
        old = DigestIndex((fd("old/name.txt"),))
        new = DigestIndex((fd("new/name.txt"),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (("old/name.txt", "new/name.txt"),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_pairs_are_one_to_one_in_sorted_order(self) -> None:
        old = DigestIndex((fd("o2"), fd("o1")))
        new = DigestIndex((fd("n2"), fd("n1"), fd("n3")))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (("o1", "n1"), ("o2", "n2")))
        self.assertEqual(diff.added, ("n3",))
        self.assertEqual(diff.removed, ())

    def test_surplus_removed_duplicates_stay_removed(self) -> None:
        old = DigestIndex((fd("a"), fd("b")))
        new = DigestIndex((fd("c"),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (("a", "c"),))
        self.assertEqual(diff.removed, ("b",))
        self.assertEqual(diff.added, ())

    def test_different_digest_is_not_rename(self) -> None:
        diff = diff_indexes(DigestIndex((fd("a"),)), DigestIndex((fd("b", sha=WORLD),)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_output_is_deterministic(self) -> None:
        old = DigestIndex((fd("x"), fd("y", sha=WORLD)))
        new = DigestIndex((fd("q", sha=WORLD), fd("p", sha=HELLO), fd("y", sha=HELLO)))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_invalid_arguments_rejected(self) -> None:
        index = DigestIndex()
        with self.assertRaises(DigestIndexError):
            diff_indexes(None, index)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, [])  # type: ignore[arg-type]


class EndToEndTests(unittest.TestCase):
    def test_build_and_diff_a_rename_with_mode_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"hello")
            before = build_index(root)
            (root / "a.txt").rename(root / "b.txt")
            os.chmod(root / "b.txt", 0o600)
            after = build_index(root)
            diff = diff_indexes(before, after)
            self.assertEqual(diff.renamed, (("a.txt", "b.txt"),))
            self.assertEqual(diff.mode_changed, ())
            self.assertNotEqual(before.digest(), after.digest())


if __name__ == "__main__":
    unittest.main()
