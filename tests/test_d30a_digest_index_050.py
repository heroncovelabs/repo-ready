import dataclasses
import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_050 import (
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    ModeChange,
    RenamePair,
    build_index,
    canonical_text,
    diff_indexes,
    index_digest,
    make_index,
)

HA = "a" * 64
HB = "b" * 64
HC = "c" * 64


def rec(path: str, sha: str = HA, size: int = 1, mode: int = 0o644) -> FileRecord:
    return FileRecord(path, sha, size, mode)


def sha_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FileRecordTests(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = FileRecord("src/a.py", HA, 0, 0o755)
        self.assertEqual((r.path, r.sha256, r.size, r.mode), ("src/a.py", HA, 0, 0o755))

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec("a").size = 2  # type: ignore[misc]

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord(b"a", HA, 1, 0o644)  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("/etc/passwd")

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\\b")

    def test_rejects_trailing_slash(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a/")

    def test_rejects_dot_components(self) -> None:
        for bad in ("a//b", "./a", "a/../b", "a/./b"):
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                rec(bad)

    def test_rejects_control_characters(self) -> None:
        for bad in ("a\nb", "a\x00b", "a\tb", "a\x7fb"):
            with self.subTest(path=repr(bad)), self.assertRaises(DigestIndexError):
                rec(bad)

    def test_rejects_lone_surrogate(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("bad\udcffname")

    def test_rejects_uppercase_hex(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", "A" * 64, 1, 0o644)

    def test_rejects_short_or_non_hex_digest(self) -> None:
        for bad in ("a" * 63, "a" * 65, "g" * 64, ""):
            with self.subTest(sha=bad), self.assertRaises(DigestIndexError):
                FileRecord("a", bad, 1, 0o644)

    def test_rejects_non_str_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", bytes(32), 1, 0o644)  # type: ignore[arg-type]

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HA, -1, 0o644)

    def test_rejects_float_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HA, 1.0, 0o644)  # type: ignore[arg-type]

    def test_rejects_bool_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HA, True, 0o644)  # type: ignore[arg-type]

    def test_accepts_huge_size_without_overflow(self) -> None:
        self.assertEqual(FileRecord("a", HA, 10**30, 0o644).size, 10**30)

    def test_rejects_huge_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HA, 1, 0o10000)

    def test_rejects_negative_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HA, 1, -1)

    def test_rejects_non_int_mode(self) -> None:
        for bad in ("644", 420.0, None, [], True):
            with self.subTest(mode=bad), self.assertRaises(DigestIndexError):
                FileRecord("a", HA, 1, bad)  # type: ignore[arg-type]

    def test_rejects_huge_integer_mode_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HA, 1, 10**400)


class DigestIndexTests(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(DigestIndex().records, ())
        self.assertEqual(DigestIndex(()).records, ())

    def test_sorts_by_path(self) -> None:
        idx = DigestIndex((rec("b"), rec("a/z"), rec("a")))
        self.assertEqual([r.path for r in idx.records], ["a", "a/z", "b"])

    def test_sort_is_codepoint_order(self) -> None:
        idx = DigestIndex((rec("b"), rec("B"), rec("a")))
        self.assertEqual([r.path for r in idx.records], ["B", "a", "b"])

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("a"), rec("a", HB)))

    def test_rejects_list_instead_of_tuple(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([rec("a")])  # type: ignore[arg-type]

    def test_rejects_non_record_entries(self) -> None:
        for bad in (("a",), (None,), ([rec("a")],)):
            with self.subTest(entry=bad), self.assertRaises(DigestIndexError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_rejects_unhashable_record_without_type_error(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(({"path": "a"},))  # type: ignore[arg-type]

    def test_make_index_from_iterable(self) -> None:
        idx = make_index(r for r in [rec("y"), rec("x")])
        self.assertEqual([r.path for r in idx.records], ["x", "y"])

    def test_make_index_rejects_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index("abc")  # type: ignore[arg-type]

    def test_make_index_rejects_non_iterable(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index(42)  # type: ignore[arg-type]

    def test_make_index_rejects_non_record(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index([rec("a"), "b"])  # type: ignore[list-item]

    def test_make_index_rejects_duplicates(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index([rec("a"), rec("a")])


class CanonicalTextTests(unittest.TestCase):
    def test_empty_index_text_is_empty(self) -> None:
        self.assertEqual(canonical_text(DigestIndex()), "")

    def test_line_format(self) -> None:
        idx = make_index([FileRecord("dir/f 1.txt", HA, 12, 0o755)])
        self.assertEqual(canonical_text(idx), f"{HA} 0755 12 dir/f 1.txt\n")

    def test_order_independent(self) -> None:
        one = make_index([rec("a"), rec("b", HB)])
        two = make_index([rec("b", HB), rec("a")])
        self.assertEqual(canonical_text(one), canonical_text(two))
        self.assertEqual(index_digest(one), index_digest(two))

    def test_digest_is_sha256_of_text(self) -> None:
        idx = make_index([rec("a")])
        expected = hashlib.sha256(canonical_text(idx).encode("utf-8")).hexdigest()
        self.assertEqual(index_digest(idx), expected)

    def test_digest_changes_with_mode(self) -> None:
        self.assertNotEqual(
            index_digest(make_index([rec("a", mode=0o644)])),
            index_digest(make_index([rec("a", mode=0o755)])),
        )

    def test_digest_changes_with_size(self) -> None:
        self.assertNotEqual(
            index_digest(make_index([rec("a", size=1)])),
            index_digest(make_index([rec("a", size=2)])),
        )

    def test_rejects_non_index(self) -> None:
        for bad in (None, [], (), "x", {}):
            with self.subTest(value=bad), self.assertRaises(DigestIndexError):
                canonical_text(bad)  # type: ignore[arg-type]
            with self.subTest(value=bad), self.assertRaises(DigestIndexError):
                index_digest(bad)  # type: ignore[arg-type]


class DiffTests(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        idx = make_index([rec("a"), rec("b", HB)])
        diff = diff_indexes(idx, idx)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff())

    def test_empty_vs_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)

    def test_added(self) -> None:
        diff = diff_indexes(DigestIndex(), make_index([rec("b", HB), rec("a")]))
        self.assertEqual(diff.added, ("a", "b"))
        self.assertFalse(diff.identical)

    def test_removed(self) -> None:
        diff = diff_indexes(make_index([rec("b", HB), rec("a")]), DigestIndex())
        self.assertEqual(diff.removed, ("a", "b"))

    def test_modified_by_digest(self) -> None:
        diff = diff_indexes(make_index([rec("a")]), make_index([rec("a", HB)]))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_modified_by_size_only(self) -> None:
        diff = diff_indexes(make_index([rec("a", size=1)]), make_index([rec("a", size=2)]))
        self.assertEqual(diff.modified, ("a",))

    def test_mode_change_reported(self) -> None:
        diff = diff_indexes(make_index([rec("a", mode=0o644)]), make_index([rec("a", mode=0o755)]))
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o755),))
        self.assertEqual(diff.modified, ())

    def test_mode_change_ignored_when_check_mode_false(self) -> None:
        diff = diff_indexes(
            make_index([rec("a", mode=0o644)]),
            make_index([rec("a", mode=0o755)]),
            check_mode=False,
        )
        self.assertTrue(diff.identical)

    def test_mode_and_content_change_both_reported(self) -> None:
        diff = diff_indexes(
            make_index([rec("a", HA, mode=0o644)]),
            make_index([rec("a", HB, mode=0o600)]),
        )
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, (ModeChange("a", 0o644, 0o600),))

    def test_rename_pairs_identical_content(self) -> None:
        old = make_index([rec("old/name.txt", HC, size=5)])
        new = make_index([rec("new/name.txt", HC, size=5)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.txt", "new/name.txt"),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_same_digest_different_size_is_not_rename(self) -> None:
        old = make_index([rec("x", HC, size=5)])
        new = make_index([rec("y", HC, size=6)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("y",))
        self.assertEqual(diff.removed, ("x",))

    def test_rename_with_mode_change_reports_mode(self) -> None:
        old = make_index([rec("a", HC, mode=0o644)])
        new = make_index([rec("b", HC, mode=0o755)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "b"),))
        self.assertEqual(diff.mode_changed, (ModeChange("b", 0o644, 0o755),))

    def test_rename_mode_ignored_when_check_mode_false(self) -> None:
        old = make_index([rec("a", HC, mode=0o644)])
        new = make_index([rec("b", HC, mode=0o755)])
        diff = diff_indexes(old, new, check_mode=False)
        self.assertEqual(diff.renamed, (RenamePair("a", "b"),))
        self.assertEqual(diff.mode_changed, ())

    def test_duplicate_content_pairs_deterministically(self) -> None:
        old = make_index([rec("z", HC), rec("m", HC)])
        new = make_index([rec("q", HC), rec("c", HC)])
        diff = diff_indexes(old, new)
        # removed paths sorted (m, z) take added paths sorted (c, q) in order
        self.assertEqual(
            diff.renamed,
            (RenamePair("m", "c"), RenamePair("z", "q")),
        )
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_extra_duplicate_stays_unpaired(self) -> None:
        old = make_index([rec("a", HC)])
        new = make_index([rec("b", HC), rec("c", HC)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "b"),))
        self.assertEqual(diff.added, ("c",))

    def test_rename_does_not_count_as_modified(self) -> None:
        diff = diff_indexes(make_index([rec("a", HC)]), make_index([rec("b", HC)]))
        self.assertEqual(diff.modified, ())

    def test_diff_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            IndexDiff().added = ("x",)  # type: ignore[misc]

    def test_rejects_non_index_arguments(self) -> None:
        idx = DigestIndex()
        for old, new in ((None, idx), (idx, []), ("a", "b"), (idx, {})):
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_indexes(old, new)  # type: ignore[arg-type]

    def test_rejects_non_bool_check_mode(self) -> None:
        for bad in (1, 0, None, "yes"):
            with self.subTest(check_mode=bad), self.assertRaises(DigestIndexError):
                diff_indexes(DigestIndex(), DigestIndex(), check_mode=bad)  # type: ignore[arg-type]


class BuildIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"x", mode: int | None = None) -> Path:
        path = self.root.joinpath(*rel.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root).records, ())

    def test_indexes_files_recursively(self) -> None:
        self.write("b/two.txt", b"two")
        self.write("a.txt", b"one")
        idx = build_index(self.root)
        self.assertEqual([r.path for r in idx.records], ["a.txt", "b/two.txt"])
        self.assertEqual(idx.records[0].sha256, sha_of(b"one"))
        self.assertEqual(idx.records[0].size, 3)

    def test_accepts_str_and_pathlike(self) -> None:
        self.write("f", b"d")
        self.assertEqual(build_index(str(self.root)), build_index(self.root))

    def test_records_permission_bits(self) -> None:
        self.write("run.sh", b"#", mode=0o755)
        self.write("plain", b"p", mode=0o600)
        modes = {r.path: r.mode for r in build_index(self.root).records}
        self.assertEqual(modes, {"run.sh": 0o755, "plain": 0o600})

    def test_mode_mask_ignores_file_type_bits(self) -> None:
        path = self.write("f", b"z", mode=0o640)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)
        self.assertEqual(build_index(self.root).records[0].mode, 0o640)

    def test_ignore_by_basename(self) -> None:
        self.write("keep.txt")
        self.write("sub/drop.pyc")
        idx = build_index(self.root, ignore=["*.pyc"])
        self.assertEqual([r.path for r in idx.records], ["keep.txt"])

    def test_ignore_by_relative_path(self) -> None:
        self.write("keep/a.txt")
        self.write("docs/b.txt")
        idx = build_index(self.root, ignore=["docs/*"])
        self.assertEqual([r.path for r in idx.records], ["keep/a.txt"])

    def test_ignored_directory_is_pruned(self) -> None:
        self.write("build/out/x.bin")
        self.write("src/y.py")
        idx = build_index(self.root, ignore=("build",))
        self.assertEqual([r.path for r in idx.records], ["src/y.py"])

    def test_ignore_accepts_generator(self) -> None:
        self.write("a.log")
        self.write("a.txt")
        idx = build_index(self.root, ignore=(p for p in ["*.log"]))
        self.assertEqual([r.path for r in idx.records], ["a.txt"])

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.MD")
        idx = build_index(self.root, ignore=["*.md"])
        self.assertEqual(len(idx.records), 1)

    def test_default_ignore_is_empty(self) -> None:
        self.write("x.pyc")
        self.assertEqual(len(build_index(self.root).records), 1)

    def test_rejects_ignore_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")  # type: ignore[arg-type]

    def test_rejects_non_str_glob(self) -> None:
        for bad in ([b"*.pyc"], [None], [["*.pyc"]]):
            with self.subTest(ignore=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=bad)  # type: ignore[arg-type]

    def test_rejects_empty_or_nul_glob(self) -> None:
        for bad in ([""], ["a\x00b"]):
            with self.subTest(ignore=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=bad)

    def test_rejects_non_iterable_ignore(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=5)  # type: ignore[arg-type]

    def test_rejects_missing_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_rejects_file_as_root(self) -> None:
        path = self.write("f")
        with self.assertRaises(DigestIndexError):
            build_index(path)

    def test_rejects_bad_root_types(self) -> None:
        for bad in (None, 3, b"/tmp", ["/tmp"]):
            with self.subTest(root=bad), self.assertRaises(DigestIndexError):
                build_index(bad)

    def test_rejects_empty_root_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index("")

    def test_rejects_symlink(self) -> None:
        self.write("target.txt")
        try:
            os.symlink(self.root / "target.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_symlink_matching_ignore_is_skipped(self) -> None:
        self.write("target.txt")
        try:
            os.symlink(self.root / "target.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        idx = build_index(self.root, ignore=["link.txt"])
        self.assertEqual([r.path for r in idx.records], ["target.txt"])

    def test_same_tree_gives_same_digest(self) -> None:
        self.write("a/1", b"1")
        self.write("b", b"2")
        first = index_digest(build_index(self.root))
        second = index_digest(build_index(self.root))
        self.assertEqual(first, second)

    def test_build_then_diff_detects_rename(self) -> None:
        self.write("old.txt", b"same")
        with tempfile.TemporaryDirectory() as other_dir:
            (Path(other_dir) / "new.txt").write_bytes(b"same")
            diff = diff_indexes(build_index(self.root), build_index(other_dir))
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt"),))

if __name__ == "__main__":
    unittest.main()
