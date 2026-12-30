import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_070 import (
    DigestEntry,
    DigestIndex,
    DigestIndexError,
    IndexDiff,
    RenamePair,
    build_index,
    check_modes,
    diff_indexes,
    index_digest,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()


def entry(path: str = "a.txt", sha: str = H_A, mode: int = 0o644) -> DigestEntry:
    return DigestEntry(path, sha, mode)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"alpha\n", mode: int = 0o644) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, mode)
        return path


# ---------------------------------------------------------------- DigestEntry


class TestDigestEntry(unittest.TestCase):
    def test_happy_path_fields(self) -> None:
        e = entry("dir/file.txt", H_B, 0o755)
        self.assertEqual((e.path, e.sha256, e.mode), ("dir/file.txt", H_B, 0o755))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry().path = "other"  # type: ignore[misc]

    def test_mode_boundaries_accepted(self) -> None:
        self.assertEqual(entry(mode=0).mode, 0)
        self.assertEqual(entry(mode=0o7777).mode, 0o7777)

    def test_mode_above_max_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(mode=0o10000)

    def test_negative_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(mode=-1)

    def test_bool_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(mode=True)

    def test_float_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(mode=420.0)  # type: ignore[arg-type]

    def test_huge_int_mode_rejected_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(mode=10**400)

    def test_list_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(mode=[0o644])  # type: ignore[arg-type]

    def test_uppercase_sha_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(sha=H_A.upper())

    def test_short_sha_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(sha="abc")

    def test_non_string_sha_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(sha=b"0" * 64)  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path="")

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path=["a.txt"])  # type: ignore[arg-type]

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path="/etc/passwd")

    def test_parent_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path="a/../b")

    def test_dot_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path="./a")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path="a/")

    def test_empty_segment_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path="a//b")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path="a\\b")

    def test_nul_in_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path="a\x00b")

    def test_lone_surrogate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            entry(path="bad\udcff")


# ---------------------------------------------------------------- DigestIndex


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(index.entries, ())
        self.assertEqual(index.paths(), ())
        self.assertEqual(index.by_path(), {})

    def test_entries_sorted_by_path(self) -> None:
        index = DigestIndex((entry("b"), entry("a"), entry("a/z")))
        self.assertEqual(index.paths(), ("a", "a/z", "b"))

    def test_equal_content_in_any_order_compares_equal(self) -> None:
        one = DigestIndex((entry("b"), entry("a")))
        two = DigestIndex((entry("a"), entry("b")))
        self.assertEqual(one, two)

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", sha=H_B)))

    def test_list_instead_of_tuple_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]

    def test_non_entry_item_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((("a", H_A, 0o644),))  # type: ignore[arg-type]

    def test_by_path_maps_entries(self) -> None:
        index = DigestIndex((entry("a"),))
        self.assertEqual(index.by_path(), {"a": entry("a")})

    def test_from_records_happy_path(self) -> None:
        index = DigestIndex.from_records(
            [{"path": "b", "sha256": H_B, "mode": 0o600}, {"path": "a", "sha256": H_A, "mode": 0o644}]
        )
        self.assertEqual(index.paths(), ("a", "b"))
        self.assertEqual(index.by_path()["b"].mode, 0o600)

    def test_from_records_empty_iterable(self) -> None:
        self.assertEqual(DigestIndex.from_records([]), DigestIndex())

    def test_from_records_rejects_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records("abc")  # type: ignore[arg-type]

    def test_from_records_rejects_mapping_as_collection(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records({"path": "a"})  # type: ignore[arg-type]

    def test_from_records_rejects_non_iterable(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records(5)  # type: ignore[arg-type]

    def test_from_records_rejects_non_mapping_record(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([["a", H_A, 0o644]])  # type: ignore[list-item]

    def test_from_records_rejects_missing_key(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([{"path": "a", "sha256": H_A}])

    def test_from_records_rejects_unknown_key(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([{"path": "a", "sha256": H_A, "mode": 0o644, "size": 3}])

    def test_from_records_rejects_bad_value(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records([{"path": "a", "sha256": "zz", "mode": 0o644}])

    def test_from_records_rejects_duplicate_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_records(
                [{"path": "a", "sha256": H_A, "mode": 0o644}, {"path": "a", "sha256": H_B, "mode": 0o644}]
            )


# ---------------------------------------------------------------- build_index


class TestBuildIndex(TempTreeCase):
    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_records_sha_and_mode(self) -> None:
        self.write("a.txt", b"alpha\n", 0o600)
        index = build_index(self.root)
        self.assertEqual(index.entries, (DigestEntry("a.txt", H_A, 0o600),))

    def test_nested_paths_use_posix_separators(self) -> None:
        self.write("pkg/sub/b.txt", b"beta\n")
        self.assertEqual(build_index(self.root).paths(), ("pkg/sub/b.txt",))

    def test_accepts_string_root(self) -> None:
        self.write("a.txt")
        self.assertEqual(build_index(str(self.root)).paths(), ("a.txt",))

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root_rejected(self) -> None:
        path = self.write("a.txt")
        with self.assertRaises(DigestIndexError):
            build_index(path)

    def test_non_path_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(42)  # type: ignore[arg-type]

    def test_ignore_full_relative_glob(self) -> None:
        self.write("keep.txt")
        self.write("pkg/skip.log")
        index = build_index(self.root, ignore=["pkg/*.log"])
        self.assertEqual(index.paths(), ("keep.txt",))

    def test_ignore_basename_glob_applies_at_any_depth(self) -> None:
        self.write("a.pyc")
        self.write("x/y/b.pyc")
        self.write("x/c.txt")
        self.assertEqual(build_index(self.root, ignore=["*.pyc"]).paths(), ("x/c.txt",))

    def test_ignore_directory_prunes_subtree(self) -> None:
        self.write("build/out.bin")
        self.write("build/deep/more.bin")
        self.write("src.txt")
        self.assertEqual(build_index(self.root, ignore=["build"]).paths(), ("src.txt",))

    def test_ignore_trailing_slash_directory(self) -> None:
        self.write("build/out.bin")
        self.write("src.txt")
        self.assertEqual(build_index(self.root, ignore=["build/"]).paths(), ("src.txt",))

    def test_ignore_glob_only_slashes_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["/"])

    def test_ignore_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")  # type: ignore[arg-type]

    def test_ignore_non_string_item_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[1])  # type: ignore[list-item]

    def test_ignore_empty_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_ignore_none_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=None)  # type: ignore[arg-type]

    def test_ignore_empty_list_keeps_everything(self) -> None:
        self.write("a.txt")
        self.assertEqual(build_index(self.root, ignore=[]).paths(), ("a.txt",))

    @unittest.skipIf(not hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_followed_or_recorded(self) -> None:
        target = self.write("real.txt")
        os.symlink(target, self.root / "link.txt")
        self.assertEqual(build_index(self.root).paths(), ("real.txt",))

    def test_build_is_deterministic(self) -> None:
        for name in ("c", "a/b", "a/a", "z"):
            self.write(name)
        self.assertEqual(build_index(self.root), build_index(self.root))

    def test_large_file_hashed_in_chunks(self) -> None:
        data = b"x" * (1 << 17) + b"tail"
        self.write("big.bin", data)
        index = build_index(self.root)
        self.assertEqual(index.entries[0].sha256, hashlib.sha256(data).hexdigest())


# ---------------------------------------------------------------- diff_indexes


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        index = DigestIndex((entry("a"),))
        diff = diff_indexes(index, index)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff())

    def test_empty_indexes_identical(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)

    def test_added_path(self) -> None:
        diff = diff_indexes(DigestIndex(), DigestIndex((entry("a"),)))
        self.assertEqual(diff.added, ("a",))
        self.assertFalse(diff.identical)

    def test_removed_path(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a"),)), DigestIndex())
        self.assertEqual(diff.removed, ("a",))

    def test_content_modified(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a"),)), DigestIndex((entry("a", sha=H_B),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_mode_changed_only(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a"),)), DigestIndex((entry("a", mode=0o755),)))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.identical)

    def test_content_and_mode_changed_reported_in_both(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a"),)), DigestIndex((entry("a", sha=H_B, mode=0o600),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_paired_on_same_content_and_mode(self) -> None:
        old = DigestIndex((entry("old.txt", H_A, 0o644),))
        new = DigestIndex((entry("new.txt", H_A, 0o644),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old.txt", "new.txt", H_A, 0o644),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_not_paired_when_mode_differs(self) -> None:
        old = DigestIndex((entry("old.txt", H_A, 0o644),))
        new = DigestIndex((entry("new.txt", H_A, 0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("new.txt",))
        self.assertEqual(diff.removed, ("old.txt",))

    def test_rename_pairing_is_one_to_one_in_sorted_order(self) -> None:
        old = DigestIndex((entry("o1", H_A), entry("o2", H_A)))
        new = DigestIndex((entry("n2", H_A), entry("n1", H_A), entry("n3", H_A)))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("o1", "n1", H_A, 0o644), RenamePair("o2", "n2", H_A, 0o644)),
        )
        self.assertEqual(diff.added, ("n3",))
        self.assertEqual(diff.removed, ())

    def test_rename_different_content_not_paired(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a", H_A),)), DigestIndex((entry("b", H_B),)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_rename_pairs_sorted_by_old_path(self) -> None:
        old = DigestIndex((entry("z", H_B), entry("y", H_A)))
        new = DigestIndex((entry("b2", H_B), entry("a2", H_A)))
        diff = diff_indexes(old, new)
        self.assertEqual([p.old_path for p in diff.renamed], ["y", "z"])

    def test_diff_is_deterministic_and_sorted(self) -> None:
        old = DigestIndex((entry("m"), entry("k")))
        new = DigestIndex((entry("q"), entry("p")))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, tuple(sorted(diff.added)))
        self.assertEqual(diff.removed, tuple(sorted(diff.removed)))

    def test_non_index_old_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]

    def test_non_index_new_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]

    def test_diff_of_built_trees_detects_rename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "one.txt").write_bytes(b"same\n")
            before = build_index(root)
            (root / "one.txt").rename(root / "two.txt")
            after = build_index(root)
        diff = diff_indexes(before, after)
        self.assertEqual([(p.old_path, p.new_path) for p in diff.renamed], [("one.txt", "two.txt")])


# ---------------------------------------------------------------- check_modes


class TestCheckModes(unittest.TestCase):
    def test_all_allowed_returns_empty(self) -> None:
        index = DigestIndex((entry("a", mode=0o644), entry("b", mode=0o755)))
        self.assertEqual(check_modes(index, [0o644, 0o755]), ())

    def test_violations_sorted_by_path(self) -> None:
        index = DigestIndex((entry("z", mode=0o777), entry("a", mode=0o600), entry("m", mode=0o644)))
        self.assertEqual(check_modes(index, [0o644]), (entry("a", mode=0o600), entry("z", mode=0o777)))

    def test_empty_allowed_flags_everything(self) -> None:
        index = DigestIndex((entry("a"),))
        self.assertEqual(check_modes(index, []), (entry("a"),))

    def test_empty_index_has_no_violations(self) -> None:
        self.assertEqual(check_modes(DigestIndex(), [0o644]), ())

    def test_allowed_accepts_generator(self) -> None:
        index = DigestIndex((entry("a"),))
        self.assertEqual(check_modes(index, (m for m in [0o644])), ())

    def test_allowed_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            check_modes(DigestIndex(), "644")  # type: ignore[arg-type]

    def test_allowed_bad_mode_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            check_modes(DigestIndex(), [0o10000])

    def test_allowed_bool_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            check_modes(DigestIndex(), [True])  # type: ignore[list-item]

    def test_allowed_none_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            check_modes(DigestIndex(), None)  # type: ignore[arg-type]

    def test_index_must_be_digest_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            check_modes([entry()], [0o644])  # type: ignore[arg-type]


# ---------------------------------------------------------------- index_digest


class TestIndexDigest(unittest.TestCase):
    def test_empty_index_digest_is_sha256_of_empty_text(self) -> None:
        self.assertEqual(index_digest(DigestIndex()), hashlib.sha256(b"").hexdigest())

    def test_canonical_text_form(self) -> None:
        index = DigestIndex((entry("a.txt", H_A, 0o644),))
        expected = hashlib.sha256(f"0644 {H_A} a.txt\n".encode()).hexdigest()
        self.assertEqual(index_digest(index), expected)

    def test_order_independent(self) -> None:
        one = DigestIndex((entry("a"), entry("b", H_B)))
        two = DigestIndex((entry("b", H_B), entry("a")))
        self.assertEqual(index_digest(one), index_digest(two))

    def test_content_change_changes_digest(self) -> None:
        self.assertNotEqual(
            index_digest(DigestIndex((entry("a"),))),
            index_digest(DigestIndex((entry("a", H_B),))),
        )

    def test_mode_change_changes_digest(self) -> None:
        self.assertNotEqual(
            index_digest(DigestIndex((entry("a", mode=0o644),))),
            index_digest(DigestIndex((entry("a", mode=0o600),))),
        )

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_digest({})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
