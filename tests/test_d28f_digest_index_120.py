import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_120 import (
    DigestIndex,
    DigestIndexError,
    FileDigest,
    IndexDiff,
    RenamePair,
    build_index,
    canonical_text,
    diff_indexes,
    index_digest,
    index_from_records,
)

A = "a" * 64
B = "b" * 64
C = "c" * 64


def fd(path: str, sha: str = A, mode: int = 0o644, size: int = 1) -> FileDigest:
    return FileDigest(path=path, sha256=sha, mode=mode, size=size)


def rec(path: object = "x.txt", sha256: object = A, mode: object = 0o644, size: object = 1) -> dict:
    return {"path": path, "sha256": sha256, "mode": mode, "size": size}


class TestFileDigest(unittest.TestCase):
    def test_valid_entry_is_frozen(self) -> None:
        entry = fd("src/a.py")
        self.assertEqual((entry.path, entry.sha256, entry.mode, entry.size), ("src/a.py", A, 0o644, 1))
        with self.assertRaises(AttributeError):
            entry.path = "other"  # type: ignore[misc]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd("")

    def test_rejects_non_string_path(self) -> None:
        for bad in (None, 1, b"a.txt", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                fd(bad)  # type: ignore[arg-type]

    def test_rejects_absolute_and_drive_paths(self) -> None:
        for bad in ("/etc/passwd", "C:/x", "C:x"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                fd(bad)

    def test_rejects_unsafe_segments(self) -> None:
        for bad in ("../a", "a/../b", "./a", "a//b", "a/", "a\\b", "a\x00b"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                fd(bad)

    def test_rejects_malformed_sha256(self) -> None:
        for bad in ("", "A" * 64, "a" * 63, "a" * 65, "g" * 64, None, 12, b"a" * 64):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                fd("a", sha=bad)  # type: ignore[arg-type]

    def test_rejects_bool_and_non_int_mode(self) -> None:
        for bad in (True, False, 0.5, "644", None):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                fd("a", mode=bad)  # type: ignore[arg-type]

    def test_mode_bounds(self) -> None:
        self.assertEqual(fd("a", mode=0).mode, 0)
        self.assertEqual(fd("a", mode=0o7777).mode, 0o7777)
        for bad in (-1, 0o10000, 1 << 70):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                fd("a", mode=bad)

    def test_size_bounds_and_types(self) -> None:
        self.assertEqual(fd("a", size=0).size, 0)
        for bad in (-1, 1 << 64, True, 1.0, "1", None):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                fd("a", size=bad)  # type: ignore[arg-type]

    def test_huge_integer_is_rejected_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd("a", mode=10**400)
        with self.assertRaises(DigestIndexError):
            fd("a", size=10**400)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(len(index), 0)
        self.assertEqual(canonical_text(index), "")
        self.assertIsNone(index.get("anything"))

    def test_entries_are_sorted_by_path(self) -> None:
        index = DigestIndex(entries=(fd("b"), fd("a"), fd("a-b"), fd("a/z")))
        self.assertEqual([e.path for e in index.entries], ["a", "a-b", "a/z", "b"])

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(entries=(fd("a"), fd("a", sha=B)))

    def test_entries_must_be_tuple(self) -> None:
        for bad in ([fd("a")], None, "a"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestIndex(entries=bad)  # type: ignore[arg-type]

    def test_entries_must_be_file_digests(self) -> None:
        for bad in (("a",), (["a", A, 0o644, 1],), (rec(),)):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                DigestIndex(entries=bad)  # type: ignore[arg-type]

    def test_get_returns_entry_or_none(self) -> None:
        index = DigestIndex(entries=(fd("a"),))
        self.assertEqual(index.get("a"), fd("a"))
        self.assertIsNone(index.get("b"))
        with self.assertRaises(DigestIndexError):
            index.get("../a")
        with self.assertRaises(DigestIndexError):
            index.get(None)  # type: ignore[arg-type]


class TestIndexFromRecords(unittest.TestCase):
    def test_builds_sorted_index(self) -> None:
        index = index_from_records([rec("z"), rec("a", sha256=B)])
        self.assertEqual([e.path for e in index.entries], ["a", "z"])

    def test_empty_iterable_gives_empty_index(self) -> None:
        self.assertEqual(len(index_from_records([])), 0)
        self.assertEqual(len(index_from_records(iter(()))), 0)

    def test_rejects_non_iterable_or_string_records(self) -> None:
        for bad in (None, 5, "abc", b"abc", rec()):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                index_from_records(bad)  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self) -> None:
        for bad in (None, ["x.txt", A, 0o644, 1], ("x",), "x.txt"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                index_from_records([bad])  # type: ignore[list-item]

    def test_rejects_missing_key(self) -> None:
        record = rec()
        del record["size"]
        with self.assertRaises(DigestIndexError):
            index_from_records([record])

    def test_rejects_unknown_key(self) -> None:
        record = rec()
        record["extra"] = 1
        with self.assertRaises(DigestIndexError):
            index_from_records([record])

    def test_rejects_non_string_key(self) -> None:
        record = rec()
        record[1] = "x"  # type: ignore[index]
        with self.assertRaises(DigestIndexError):
            index_from_records([record])

    def test_rejects_invalid_field_values(self) -> None:
        bad_records = [
            rec(path=""),
            rec(path=["x"]),
            rec(sha256="zz"),
            rec(mode=True),
            rec(mode=[0o644]),
            rec(size=-1),
            rec(size=10**400),
        ]
        for record in bad_records:
            with self.subTest(record=record), self.assertRaises(DigestIndexError):
                index_from_records([record])

    def test_rejects_duplicate_paths_across_records(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_from_records([rec("a"), rec("a", sha256=B)])

    def test_error_names_failing_record_position(self) -> None:
        with self.assertRaises(DigestIndexError) as ctx:
            index_from_records([rec("a"), rec("b", mode=-1)])
        self.assertIn("mode", str(ctx.exception))


class TestCanonicalText(unittest.TestCase):
    def test_format_and_order(self) -> None:
        index = DigestIndex(entries=(fd("b.txt", sha=B, mode=0o755, size=7), fd("a.txt", sha=A)))
        self.assertEqual(
            canonical_text(index),
            f"{A}  0644  1  a.txt\n{B}  0755  7  b.txt\n",
        )

    def test_rejects_non_index(self) -> None:
        for bad in (None, [fd("a")], {"a": 1}, "text"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                canonical_text(bad)  # type: ignore[arg-type]

    def test_digest_matches_text_hash(self) -> None:
        index = DigestIndex(entries=(fd("a"),))
        expected = hashlib.sha256(canonical_text(index).encode("utf-8")).hexdigest()
        self.assertEqual(index_digest(index), expected)

    def test_digest_is_insensitive_to_input_order(self) -> None:
        one = index_from_records([rec("a"), rec("b", sha256=B)])
        two = index_from_records([rec("b", sha256=B), rec("a")])
        self.assertEqual(index_digest(one), index_digest(two))

    def test_digest_changes_with_mode(self) -> None:
        one = DigestIndex(entries=(fd("a", mode=0o644),))
        two = DigestIndex(entries=(fd("a", mode=0o755),))
        self.assertNotEqual(index_digest(one), index_digest(two))

    def test_empty_index_digest_is_sha256_of_empty(self) -> None:
        self.assertEqual(index_digest(DigestIndex()), hashlib.sha256(b"").hexdigest())

    def test_index_digest_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_digest(None)  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self) -> None:
        index = DigestIndex(entries=(fd("a"), fd("b", sha=B)))
        diff = diff_indexes(index, index)
        self.assertEqual(diff, IndexDiff())
        self.assertTrue(diff.is_clean)

    def test_two_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)

    def test_added_and_removed(self) -> None:
        old = DigestIndex(entries=(fd("gone", sha=B),))
        new = DigestIndex(entries=(fd("new", sha=C),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_clean)

    def test_modified_content(self) -> None:
        diff = diff_indexes(DigestIndex(entries=(fd("a"),)), DigestIndex(entries=(fd("a", sha=B),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.added + diff.removed + diff.renamed + diff.mode_changed, ())

    def test_mode_change_only(self) -> None:
        diff = diff_indexes(
            DigestIndex(entries=(fd("run.sh", mode=0o644),)),
            DigestIndex(entries=(fd("run.sh", mode=0o755),)),
        )
        self.assertEqual(diff.mode_changed, ("run.sh",))
        self.assertEqual(diff.modified, ())

    def test_mode_and_content_change_reported_in_both(self) -> None:
        diff = diff_indexes(
            DigestIndex(entries=(fd("a", mode=0o644),)),
            DigestIndex(entries=(fd("a", sha=B, mode=0o600),)),
        )
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_pairs_same_digest(self) -> None:
        old = DigestIndex(entries=(fd("old/name.txt", sha=A),))
        new = DigestIndex(entries=(fd("new/name.txt", sha=A),))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("old/name.txt", "new/name.txt", A, 0o644, 0o644),),
        )
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_records_mode_change(self) -> None:
        diff = diff_indexes(
            DigestIndex(entries=(fd("a.sh", mode=0o644),)),
            DigestIndex(entries=(fd("b.sh", mode=0o755),)),
        )
        self.assertEqual(diff.renamed[0].old_mode, 0o644)
        self.assertEqual(diff.renamed[0].new_mode, 0o755)

    def test_duplicate_content_pairs_deterministically(self) -> None:
        old = DigestIndex(entries=(fd("x1", sha=A), fd("x2", sha=A)))
        new = DigestIndex(entries=(fd("y1", sha=A), fd("y2", sha=A), fd("y3", sha=A)))
        diff = diff_indexes(old, new)
        self.assertEqual([(r.old_path, r.new_path) for r in diff.renamed], [("x1", "y1"), ("x2", "y2")])
        self.assertEqual(diff.added, ("y3",))
        self.assertEqual(diff.removed, ())

    def test_rename_needs_matching_digest(self) -> None:
        diff = diff_indexes(DigestIndex(entries=(fd("a", sha=A),)), DigestIndex(entries=(fd("b", sha=B),)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_diff_is_deterministic_under_input_order(self) -> None:
        old = index_from_records([rec("p1"), rec("p2", sha256=B)])
        new = index_from_records([rec("q2", sha256=B), rec("q1")])
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_rejects_non_index_arguments(self) -> None:
        index = DigestIndex()
        for old, new in ((None, index), (index, None), ([], index), (index, {})):
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_indexes(old, new)  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes, mode: int | None = None) -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if mode is not None:
            os.chmod(target, mode)

    def test_empty_directory(self) -> None:
        index = build_index(self.root)
        self.assertEqual(len(index), 0)

    def test_indexes_files_with_sha256_and_size(self) -> None:
        self.write("a.txt", b"hello")
        self.write("sub/b.bin", b"")
        index = build_index(str(self.root))
        self.assertEqual([e.path for e in index.entries], ["a.txt", "sub/b.bin"])
        self.assertEqual(index.get("a.txt").sha256, hashlib.sha256(b"hello").hexdigest())  # type: ignore[union-attr]
        self.assertEqual(index.get("a.txt").size, 5)  # type: ignore[union-attr]
        self.assertEqual(index.get("sub/b.bin").size, 0)  # type: ignore[union-attr]

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (1 << 20) + b"y" * 17
        self.write("big.dat", data)
        entry = build_index(self.root).get("big.dat")
        self.assertIsNotNone(entry)
        self.assertEqual(entry.sha256, hashlib.sha256(data).hexdigest())  # type: ignore[union-attr]
        self.assertEqual(entry.size, len(data))  # type: ignore[union-attr]

    def test_records_permission_bits(self) -> None:
        self.write("run.sh", b"#!/bin/sh\n", mode=0o755)
        self.write("plain.txt", b"x", mode=0o600)
        index = build_index(self.root)
        self.assertEqual(index.get("run.sh").mode, 0o755)  # type: ignore[union-attr]
        self.assertEqual(index.get("plain.txt").mode, 0o600)  # type: ignore[union-attr]

    def test_ignore_file_glob_matches_basename(self) -> None:
        self.write("keep.py", b"1")
        self.write("skip.pyc", b"2")
        self.write("pkg/mod.pyc", b"3")
        index = build_index(self.root, ignore=["*.pyc"])
        self.assertEqual([e.path for e in index.entries], ["keep.py"])

    def test_ignore_directory_excludes_subtree(self) -> None:
        self.write("build/out/x.o", b"1")
        self.write("src/build.py", b"2")
        index = build_index(self.root, ignore=["build"])
        self.assertEqual([e.path for e in index.entries], ["src/build.py"])

    def test_ignore_pattern_with_slash_matches_full_path(self) -> None:
        self.write("docs/a.md", b"1")
        self.write("src/docs/b.md", b"2")
        index = build_index(self.root, ignore=["docs/*.md"])
        self.assertEqual([e.path for e in index.entries], ["src/docs/b.md"])

    def test_trailing_slash_in_pattern_is_ignored_for_matching(self) -> None:
        self.write("cache/x", b"1")
        self.write("y", b"2")
        index = build_index(self.root, ignore=["cache/"])
        self.assertEqual([e.path for e in index.entries], ["y"])

    def test_ignore_none_and_empty_sequence_index_everything(self) -> None:
        self.write("a", b"1")
        self.assertEqual(len(build_index(self.root, ignore=None)), 1)
        self.assertEqual(len(build_index(self.root, ignore=[])), 1)
        self.assertEqual(len(build_index(self.root, ignore=())), 1)

    def test_rejects_bad_ignore_arguments(self) -> None:
        for bad in ("*.pyc", b"*.pyc", 5, [""], [None], ["a\x00"], [b"x"]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=bad)  # type: ignore[arg-type]

    def test_rejects_missing_or_file_root(self) -> None:
        self.write("f.txt", b"1")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "f.txt")

    def test_rejects_non_path_root(self) -> None:
        for bad in (None, 5, ["."], b"."):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index(bad)  # type: ignore[arg-type]

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_symlinks_are_rejected(self) -> None:
        self.write("real.txt", b"1")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("cannot create symlinks here")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_build_is_deterministic(self) -> None:
        for name in ("c", "a/b", "a/a"):
            self.write(name, name.encode())
        first = index_digest(build_index(self.root))
        second = index_digest(build_index(self.root))
        self.assertEqual(first, second)

    def test_diff_detects_rename_on_disk(self) -> None:
        self.write("old.txt", b"same content")
        before = build_index(self.root)
        (self.root / "old.txt").rename(self.root / "new.txt")
        after = build_index(self.root)
        diff = diff_indexes(before, after)
        self.assertEqual([(r.old_path, r.new_path) for r in diff.renamed], [("old.txt", "new.txt")])


if __name__ == "__main__":
    unittest.main()
