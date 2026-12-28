import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_170 import (
    DigestDiff,
    DigestEntry,
    DigestIndex,
    DigestIndexError,
    RenamePair,
    build_index,
    diff_indexes,
    index_from_records,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def rec(path: str, digest: str = H_A, size: int = 6, mode: int = 0o644) -> dict:
    return {"path": path, "sha256": digest, "size": size, "mode": mode}


def idx(*records: dict) -> DigestIndex:
    return index_from_records(records)


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path


class TestBuildIndex(TempTree):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex(()))

    def test_indexes_files_sorted_with_digest_size_mode(self) -> None:
        self.write("b.txt", b"beta\n", 0o600)
        self.write("pkg/a.txt", b"alpha\n", 0o644)
        index = build_index(self.root)
        self.assertEqual(
            index.entries,
            (
                DigestEntry("b.txt", H_B, 5, 0o600),
                DigestEntry("pkg/a.txt", H_A, 6, 0o644),
            ),
        )

    def test_empty_file_digest(self) -> None:
        self.write("empty", b"")
        (entry,) = build_index(self.root).entries
        self.assertEqual(entry.sha256, hashlib.sha256(b"").hexdigest())
        self.assertEqual(entry.size, 0)

    def test_ignore_glob_on_basename_and_path(self) -> None:
        self.write("keep.txt", b"alpha\n")
        self.write("drop.log", b"beta\n")
        self.write("build/out.bin", b"gamma\n")
        self.write("src/cache/x.pyc", b"x")
        index = build_index(self.root, ignore=["*.log", "build", "src/cache/*"])
        self.assertEqual([e.path for e in index.entries], ["keep.txt"])

    def test_ignore_directory_prunes_contents(self) -> None:
        self.write("skip/a.txt", b"alpha\n")
        self.write("keep.txt", b"beta\n")
        index = build_index(self.root, ignore=["skip"])
        self.assertEqual([e.path for e in index.entries], ["keep.txt"])

    def test_symlinks_are_not_indexed(self) -> None:
        self.write("real.txt", b"alpha\n")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        self.assertEqual([e.path for e in build_index(self.root).entries], ["real.txt"])

    def test_deterministic(self) -> None:
        for name in ("z", "m", "a/b", "a/a"):
            self.write(name, name.encode())
        self.assertEqual(build_index(self.root), build_index(self.root))

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root_raises(self) -> None:
        path = self.write("f.txt", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(path)

    def test_blank_ignore_glob_raises(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=[bad])

    def test_non_string_ignore_glob_raises(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[3])  # type: ignore[list-item]


class TestIndexFromRecords(unittest.TestCase):
    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex(()))

    def test_sorts_by_path(self) -> None:
        index = idx(rec("b"), rec("a", H_B))
        self.assertEqual([e.path for e in index.entries], ["a", "b"])
        self.assertEqual(index.by_path()["a"].sha256, H_B)

    def test_boundary_values_accepted(self) -> None:
        index = idx(rec("zero", size=0, mode=0), rec("max", size=10**12, mode=0o7777))
        self.assertEqual(index.by_path()["zero"].mode, 0)
        self.assertEqual(index.by_path()["max"].mode, 0o7777)

    def test_invalid_records_raise(self) -> None:
        bad_cases = [
            "not a mapping",
            rec(""),
            rec("/abs"),
            rec("a/../b"),
            rec("a//b"),
            rec("win\\path"),
            rec("x", digest="ABC"),
            rec("x", digest="g" * 64),
            rec("x", size=-1),
            rec("x", size=True),
            rec("x", mode=0o10000),
            rec("x", mode=-1),
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                index_from_records([bad])  # type: ignore[list-item]

    def test_missing_field_raises(self) -> None:
        record = rec("x")
        del record["sha256"]
        with self.assertRaises(DigestIndexError):
            index_from_records([record])

    def test_duplicate_path_raises(self) -> None:
        with self.assertRaises(DigestIndexError):
            idx(rec("a"), rec("a", H_B))


class TestDiffIndexes(unittest.TestCase):
    def test_identical(self) -> None:
        diff = diff_indexes(idx(rec("a")), idx(rec("a")))
        self.assertEqual(diff, DigestDiff())
        self.assertTrue(diff.identical)

    def test_both_empty(self) -> None:
        self.assertTrue(diff_indexes(idx(), idx()).identical)

    def test_added_and_removed(self) -> None:
        diff = diff_indexes(idx(rec("gone")), idx(rec("new", H_B)))
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_modified_content(self) -> None:
        diff = diff_indexes(idx(rec("a", H_A)), idx(rec("a", H_B)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_mode_changed(self) -> None:
        diff = diff_indexes(idx(rec("a", mode=0o644)), idx(rec("a", mode=0o600)))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())

    def test_mode_check_disabled(self) -> None:
        diff = diff_indexes(idx(rec("a", mode=0o644)), idx(rec("a", mode=0o600)), mode_check=False)
        self.assertTrue(diff.identical)

    def test_rename_detected(self) -> None:
        diff = diff_indexes(idx(rec("old/name.txt")), idx(rec("new/name.txt")))
        self.assertEqual(
            diff.renamed, (RenamePair("old/name.txt", "new/name.txt", H_A),)
        )
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_disabled(self) -> None:
        diff = diff_indexes(
            idx(rec("old")), idx(rec("new")), detect_renames=False
        )
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("old",))

    def test_rename_requires_same_size(self) -> None:
        diff = diff_indexes(idx(rec("old", size=6)), idx(rec("new", size=7)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new",))

    def test_rename_pairs_one_to_one_in_sorted_order(self) -> None:
        old = idx(rec("o1"), rec("o2"))
        new = idx(rec("n2"), rec("n1"))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("o1", "n1", H_A), RenamePair("o2", "n2", H_A)),
        )
        self.assertEqual(diff.added, ())

    def test_surplus_same_content_stays_added_or_removed(self) -> None:
        diff = diff_indexes(idx(rec("o")), idx(rec("n1"), rec("n2")))
        self.assertEqual(diff.renamed, (RenamePair("o", "n1", H_A),))
        self.assertEqual(diff.added, ("n2",))

    def test_mixed_changes_sorted(self) -> None:
        old = idx(rec("a", H_A), rec("b", H_B), rec("c", H_C), rec("d", H_A, mode=0o600))
        new = idx(rec("a", H_B), rec("b", H_B), rec("e", H_C), rec("d", H_A))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("d",))
        self.assertEqual(diff.renamed, (RenamePair("c", "e", H_C),))

    def test_non_index_input_raises(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], idx())  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(idx(), None)  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        diff = diff_indexes(idx(), idx())
        with self.assertRaises(AttributeError):
            diff.added = ("x",)  # type: ignore[misc]


class TestAwkwardCases(TempTree):
    def test_boolean_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_from_records([rec("x", mode=True)])  # type: ignore[arg-type]

    def test_basename_glob_matches_nested_file(self) -> None:
        self.write("deep/nested/trace.log", b"alpha\n")
        self.write("deep/nested/keep.txt", b"beta\n")
        index = build_index(self.root, ignore=["*.log"])
        self.assertEqual([e.path for e in index.entries], ["deep/nested/keep.txt"])

    def test_renamed_file_with_mode_change_reports_rename_only_for_mode(self) -> None:
        diff = diff_indexes(idx(rec("old", mode=0o644)), idx(rec("new", mode=0o600)))
        self.assertEqual(diff.renamed, (RenamePair("old", "new", H_A),))
        self.assertEqual(diff.mode_changed, ())

    def test_only_mode_changed_is_not_identical(self) -> None:
        diff = diff_indexes(idx(rec("a", mode=0o644)), idx(rec("a", mode=0o755)))
        self.assertFalse(diff.identical)
        self.assertEqual(diff.mode_changed, ("a",))


class TestEndToEnd(TempTree):
    def test_build_then_diff_detects_rename_and_mode(self) -> None:
        self.write("old.txt", b"alpha\n", 0o644)
        before = build_index(self.root)
        os.rename(self.root / "old.txt", self.root / "new.txt")
        os.chmod(self.root / "new.txt", 0o600)
        after = build_index(self.root)
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", H_A),))
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.modified, ())


if __name__ == "__main__":
    unittest.main()
