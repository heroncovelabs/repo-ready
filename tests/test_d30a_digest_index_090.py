import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_090 import (
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    index_digest,
    is_ignored,
    make_index,
)

HEX_A = "a" * 64
HEX_B = "b" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rec(path: str, data: bytes = b"x", mode: int = 0o644) -> FileRecord:
    return FileRecord(path=path, sha256=sha(data), mode=mode, size=len(data))


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, rel: str, data: bytes = b"x", mode: int = 0o644) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, mode)
        return path


# ---------------------------------------------------------------- FileRecord


class TestFileRecordValid(unittest.TestCase):
    def test_valid_record_fields(self) -> None:
        record = FileRecord("pkg/a.txt", HEX_A, 0o644, 0)
        self.assertEqual((record.path, record.sha256, record.mode, record.size),
                         ("pkg/a.txt", HEX_A, 0o644, 0))

    def test_boundary_mode_values(self) -> None:
        self.assertEqual(FileRecord("a", HEX_A, 0, 1).mode, 0)
        self.assertEqual(FileRecord("a", HEX_A, 0o7777, 1).mode, 0o7777)

    def test_large_size_is_accepted(self) -> None:
        self.assertEqual(FileRecord("a", HEX_A, 0, 10**18).size, 10**18)

    def test_record_is_frozen(self) -> None:
        record = FileRecord("a", HEX_A, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.path = "b"  # type: ignore[misc]


class TestFileRecordInvalidPath(unittest.TestCase):
    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(b"a", HEX_A, 0, 0)  # type: ignore[arg-type]

    def test_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("", HEX_A, 0, 0)

    def test_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("/etc/passwd", HEX_A, 0, 0)

    def test_parent_component(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a/../b", HEX_A, 0, 0)

    def test_dot_component(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("./a", HEX_A, 0, 0)

    def test_empty_component(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a//b", HEX_A, 0, 0)

    def test_trailing_slash(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a/", HEX_A, 0, 0)

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a\\b", HEX_A, 0, 0)

    def test_nul_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a\x00b", HEX_A, 0, 0)


class TestFileRecordInvalidDigestModeSize(unittest.TestCase):
    def test_sha_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", bytes(32), 0, 0)  # type: ignore[arg-type]

    def test_sha_wrong_length(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", "a" * 63, 0, 0)

    def test_sha_uppercase_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", "A" * 64, 0, 0)

    def test_sha_non_hex_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", "g" * 64, 0, 0)

    def test_sha_trailing_newline_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HEX_A + "\n", 0, 0)

    def test_mode_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", HEX_A, True, 0)  # type: ignore[arg-type]

    def test_mode_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", HEX_A, 420.0, 0)  # type: ignore[arg-type]

    def test_mode_negative_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HEX_A, -1, 0)

    def test_mode_above_max_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HEX_A, 0o10000, 0)

    def test_mode_huge_int_rejected_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HEX_A, 10**30, 0)

    def test_size_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", HEX_A, 0, False)  # type: ignore[arg-type]

    def test_size_negative_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileRecord("a", HEX_A, 0, -1)

    def test_size_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", HEX_A, 0, None)  # type: ignore[arg-type]

    def test_size_huge_int_accepted_without_overflow(self) -> None:
        self.assertEqual(FileRecord("a", HEX_A, 0, 10**30).size, 10**30)


# ---------------------------------------------------------------- make_index / DigestIndex


class TestMakeIndex(unittest.TestCase):
    def test_empty_input_gives_empty_index(self) -> None:
        index = make_index([])
        self.assertEqual(index.records, ())
        self.assertEqual(len(index), 0)

    def test_sorts_records_by_path(self) -> None:
        index = make_index([rec("z"), rec("a/b"), rec("a")])
        self.assertEqual([r.path for r in index.records], ["a", "a/b", "z"])

    def test_order_independent_equality(self) -> None:
        one = make_index([rec("x"), rec("y")])
        two = make_index([rec("y"), rec("x")])
        self.assertEqual(one, two)

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index([rec("a"), rec("a", b"other")])

    def test_non_record_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_index([rec("a"), ["a", HEX_A, 0, 0]])  # type: ignore[list-item]

    def test_none_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_index([None])  # type: ignore[list-item]

    def test_records_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            make_index(None)  # type: ignore[arg-type]

    def test_str_rejected_as_records(self) -> None:
        with self.assertRaises(TypeError):
            make_index("abc")  # type: ignore[arg-type]

    def test_mapping_rejected_as_records(self) -> None:
        with self.assertRaises(TypeError):
            make_index({"a": rec("a")})  # type: ignore[arg-type]

    def test_generator_accepted(self) -> None:
        index = make_index(rec(p) for p in ["b", "a"])
        self.assertEqual([r.path for r in index.records], ["a", "b"])


class TestDigestIndexValidation(unittest.TestCase):
    def test_records_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([rec("a")])  # type: ignore[arg-type]

    def test_items_must_be_file_records(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex((("a", HEX_A, 0, 0),))  # type: ignore[arg-type]

    def test_unsorted_records_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("b"), rec("a")))

    def test_duplicate_records_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("a"), rec("a")))

    def test_get_returns_record_or_none(self) -> None:
        index = make_index([rec("a"), rec("b/c")])
        self.assertEqual(index.get("b/c"), rec("b/c"))
        self.assertIsNone(index.get("missing"))

    def test_get_rejects_non_str(self) -> None:
        index = make_index([rec("a")])
        with self.assertRaises(TypeError):
            index.get(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------- is_ignored


class TestIsIgnored(unittest.TestCase):
    def test_no_patterns_ignores_nothing(self) -> None:
        self.assertFalse(is_ignored("a/b.txt", []))

    def test_exact_file_match(self) -> None:
        self.assertTrue(is_ignored("a/b.txt", ["a/b.txt"]))

    def test_directory_prefix_match(self) -> None:
        self.assertTrue(is_ignored("build/x/y.o", ["build"]))

    def test_suffix_glob_any_depth(self) -> None:
        self.assertTrue(is_ignored("a/b/c.pyc", ["*.pyc"]))

    def test_non_matching_glob(self) -> None:
        self.assertFalse(is_ignored("a/b.txt", ["*.pyc"]))

    def test_pattern_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored("a", [1])  # type: ignore[list-item]

    def test_blank_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("a", ["  "])

    def test_nul_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("a", ["a\x00"])

    def test_path_validated(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("../a", [])

    def test_patterns_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored("a", None)  # type: ignore[arg-type]

    def test_single_string_patterns_rejected(self) -> None:
        with self.assertRaises(TypeError):
            is_ignored("a", "*.pyc")  # type: ignore[arg-type]


# ---------------------------------------------------------------- build_index


class TestBuildIndex(TempTree):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root).records, ())

    def test_records_regular_files_with_digests(self) -> None:
        self.put("b.txt", b"beta\n", 0o600)
        self.put("sub/a.txt", b"alpha\n", 0o755)
        index = build_index(self.root)
        self.assertEqual(
            index.records,
            (
                FileRecord("b.txt", sha(b"beta\n"), 0o600, 5),
                FileRecord("sub/a.txt", sha(b"alpha\n"), 0o755, 6),
            ),
        )

    def test_empty_file_digest(self) -> None:
        self.put("empty", b"")
        record = build_index(self.root).records[0]
        self.assertEqual(record.sha256, sha(b""))
        self.assertEqual(record.size, 0)

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"0123456789" * 20000
        self.put("big.bin", data)
        self.assertEqual(build_index(self.root).records[0].sha256, sha(data))

    def test_ordering_independent_of_creation_order(self) -> None:
        self.put("c")
        self.put("a/x")
        self.put("b")
        paths = [r.path for r in build_index(self.root).records]
        self.assertEqual(paths, ["a/x", "b", "c"])

    def test_accepts_string_root(self) -> None:
        self.put("f")
        self.assertEqual(len(build_index(str(self.root))), 1)

    def test_same_tree_gives_same_index_and_digest(self) -> None:
        self.put("f", b"1")
        first = build_index(self.root)
        second = build_index(self.root)
        self.assertEqual(first, second)
        self.assertEqual(index_digest(first), index_digest(second))

    def test_ignore_exact_file(self) -> None:
        self.put("keep")
        self.put("skip.log")
        paths = [r.path for r in build_index(self.root, ["skip.log"]).records]
        self.assertEqual(paths, ["keep"])

    def test_ignore_directory_tree(self) -> None:
        self.put("build/out/x.o")
        self.put("src/main.c")
        paths = [r.path for r in build_index(self.root, ("build",)).records]
        self.assertEqual(paths, ["src/main.c"])

    def test_ignore_glob_any_depth(self) -> None:
        self.put("a.pyc")
        self.put("pkg/b.pyc")
        self.put("pkg/c.py")
        paths = [r.path for r in build_index(self.root, ["*.pyc"]).records]
        self.assertEqual(paths, ["pkg/c.py"])

    def test_ignore_nothing_matched_keeps_all(self) -> None:
        self.put("a")
        self.assertEqual(len(build_index(self.root, ["zzz"])), 1)

    def test_symlink_is_not_indexed(self) -> None:
        target = self.put("real")
        os.symlink(target, self.root / "link")
        self.assertEqual([r.path for r in build_index(self.root).records], ["real"])

    def test_symlinked_directory_not_followed(self) -> None:
        outside_dir = tempfile.TemporaryDirectory()
        self.addCleanup(outside_dir.cleanup)
        outside = Path(outside_dir.name)
        (outside / "secret").write_bytes(b"s")
        os.symlink(outside, self.root / "linkdir")
        self.assertEqual(build_index(self.root).records, ())

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root_rejected(self) -> None:
        path = self.put("f")
        with self.assertRaises(DigestIndexError):
            build_index(path)

    def test_root_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            build_index(None)  # type: ignore[arg-type]

    def test_root_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(b"/tmp")  # type: ignore[arg-type]

    def test_ignore_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, "*.pyc")  # type: ignore[arg-type]

    def test_ignore_item_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, [["*.pyc"]])  # type: ignore[list-item]

    def test_ignore_blank_item_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, [""])

    def test_ignore_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, None)  # type: ignore[arg-type]


# ---------------------------------------------------------------- diff_indexes


class TestDiffIdentical(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        index = make_index([rec("a"), rec("b")])
        diff = diff_indexes(index, index)
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))

    def test_two_empty_indexes(self) -> None:
        self.assertTrue(diff_indexes(make_index([]), make_index([])).identical)

    def test_result_is_frozen(self) -> None:
        diff = diff_indexes(make_index([]), make_index([]))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.added = ("x",)  # type: ignore[misc]


class TestDiffAddRemove(unittest.TestCase):
    def test_added(self) -> None:
        diff = diff_indexes(make_index([]), make_index([rec("b"), rec("a", b"q")]))
        self.assertEqual(diff.added, ("a", "b"))
        self.assertFalse(diff.identical)

    def test_removed(self) -> None:
        diff = diff_indexes(make_index([rec("b"), rec("a", b"q")]), make_index([]))
        self.assertEqual(diff.removed, ("a", "b"))
        self.assertEqual(diff.added, ())

    def test_removed_and_added_with_different_content_are_not_renamed(self) -> None:
        diff = diff_indexes(make_index([rec("old", b"1")]), make_index([rec("new", b"2")]))
        self.assertEqual(diff.removed, ("old",))
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.renamed, ())


class TestDiffModified(unittest.TestCase):
    def test_content_change_is_modified(self) -> None:
        diff = diff_indexes(make_index([rec("a", b"1")]), make_index([rec("a", b"2")]))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_size_change_is_modified(self) -> None:
        old = make_index([FileRecord("a", HEX_A, 0o644, 1)])
        new = make_index([FileRecord("a", HEX_A, 0o644, 2)])
        self.assertEqual(diff_indexes(old, new).modified, ("a",))

    def test_unchanged_file_not_reported(self) -> None:
        diff = diff_indexes(make_index([rec("a")]), make_index([rec("a"), rec("b", b"2")]))
        self.assertEqual(diff.modified, ())
        self.assertEqual(diff.added, ("b",))


class TestDiffMode(unittest.TestCase):
    def test_mode_change_reported(self) -> None:
        old = make_index([rec("a", mode=0o644)])
        new = make_index([rec("a", mode=0o755)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.identical)

    def test_mode_change_ignored_when_check_mode_false(self) -> None:
        old = make_index([rec("a", mode=0o644)])
        new = make_index([rec("a", mode=0o755)])
        self.assertTrue(diff_indexes(old, new, check_mode=False).identical)

    def test_content_and_mode_change_reported_separately(self) -> None:
        old = make_index([rec("a", b"1", 0o644)])
        new = make_index([rec("a", b"2", 0o755)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_check_mode_must_be_bool(self) -> None:
        index = make_index([])
        with self.assertRaises(TypeError):
            diff_indexes(index, index, check_mode=1)  # type: ignore[arg-type]

    def test_check_mode_none_rejected(self) -> None:
        index = make_index([])
        with self.assertRaises(TypeError):
            diff_indexes(index, index, check_mode=None)  # type: ignore[arg-type]


class TestDiffRename(unittest.TestCase):
    def test_simple_rename_pairs_paths(self) -> None:
        old = make_index([rec("old/name.txt", b"same")])
        new = make_index([rec("new/name.txt", b"same")])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("old/name.txt", "new/name.txt", sha(b"same")),),
        )
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())
        self.assertFalse(diff.identical)

    def test_rename_only_is_not_identical(self) -> None:
        diff = diff_indexes(make_index([rec("a", b"z")]), make_index([rec("b", b"z")]))
        self.assertFalse(diff.identical)

    def test_rename_pairing_is_deterministic_with_duplicates(self) -> None:
        old = make_index([rec("a", b"dup"), rec("b", b"dup")])
        new = make_index([rec("x", b"dup"), rec("y", b"dup"), rec("z", b"dup")])
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(p.old_path, p.new_path) for p in diff.renamed],
            [("a", "x"), ("b", "y")],
        )
        self.assertEqual(diff.added, ("z",))
        self.assertEqual(diff.removed, ())

    def test_extra_removed_duplicate_stays_removed(self) -> None:
        old = make_index([rec("a", b"dup"), rec("b", b"dup")])
        new = make_index([rec("c", b"dup")])
        diff = diff_indexes(old, new)
        self.assertEqual([(p.old_path, p.new_path) for p in diff.renamed], [("a", "c")])
        self.assertEqual(diff.removed, ("b",))

    def test_rename_does_not_double_count_modified(self) -> None:
        diff = diff_indexes(make_index([rec("a", b"1")]), make_index([rec("b", b"1")]))
        self.assertEqual(diff.modified, ())
        self.assertEqual(diff.mode_changed, ())

    def test_rename_pairs_are_sorted(self) -> None:
        old = make_index([rec("m", b"2"), rec("a", b"1")])
        new = make_index([rec("q", b"2"), rec("c", b"1")])
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(p.old_path, p.new_path) for p in diff.renamed],
            [("a", "c"), ("m", "q")],
        )

    def test_same_content_same_path_is_not_rename(self) -> None:
        diff = diff_indexes(make_index([rec("a", b"1")]), make_index([rec("a", b"1")]))
        self.assertEqual(diff.renamed, ())


class TestDiffTypes(unittest.TestCase):
    def test_old_must_be_digest_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], make_index([]))  # type: ignore[arg-type]

    def test_new_must_be_digest_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes(make_index([]), None)  # type: ignore[arg-type]

    def test_mapping_is_not_an_index(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes({}, make_index([]))  # type: ignore[arg-type]


# ---------------------------------------------------------------- index_digest


class TestIndexDigest(unittest.TestCase):
    def test_digest_is_hex_sha256(self) -> None:
        digest = index_digest(make_index([rec("a")]))
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, digest.lower())

    def test_empty_index_has_stable_digest(self) -> None:
        self.assertEqual(index_digest(make_index([])), index_digest(make_index([])))

    def test_digest_changes_with_content(self) -> None:
        self.assertNotEqual(
            index_digest(make_index([rec("a", b"1")])),
            index_digest(make_index([rec("a", b"2")])),
        )

    def test_digest_changes_with_mode(self) -> None:
        self.assertNotEqual(
            index_digest(make_index([rec("a", mode=0o644)])),
            index_digest(make_index([rec("a", mode=0o755)])),
        )

    def test_digest_independent_of_construction_order(self) -> None:
        self.assertEqual(
            index_digest(make_index([rec("a"), rec("b")])),
            index_digest(make_index([rec("b"), rec("a")])),
        )

    def test_digest_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            index_digest(None)  # type: ignore[arg-type]

    def test_digest_of_tree_matches_hand_computed_value(self) -> None:
        index = make_index([FileRecord("a", HEX_A, 0o644, 3)])
        expected = hashlib.sha256(
            b'[{"mode":420,"path":"a","sha256":"' + HEX_A.encode() + b'","size":3}]'
        ).hexdigest()
        self.assertEqual(index_digest(index), expected)


if __name__ == "__main__":
    unittest.main()
