import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from repo_ready.d29a_digest_index_090 import (
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    ModeChange,
    RenamePair,
    build_index,
    canonical_bytes,
    diff_indexes,
    find_mode_violations,
    index_digest,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_C = hashlib.sha256(b"gamma\n").hexdigest()
H_EMPTY = hashlib.sha256(b"").hexdigest()


def rec(path: str, sha: str = H_A, size: int = 6, mode: int = 0o644) -> FileRecord:
    return FileRecord(path=path, sha256=sha, size=size, mode=mode)


class TestFileRecord(unittest.TestCase):
    def test_happy_path_and_frozen(self) -> None:
        r = rec("a/b.txt")
        self.assertEqual((r.path, r.sha256, r.size, r.mode), ("a/b.txt", H_A, 6, 0o644))
        with self.assertRaises(Exception):
            r.size = 1  # type: ignore[misc]

    def test_zero_size_and_boundary_modes_accepted(self) -> None:
        self.assertEqual(rec("e", H_EMPTY, 0, 0).mode, 0)
        self.assertEqual(rec("e", H_EMPTY, 0, 0o7777).mode, 0o7777)

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path=b"a", sha256=H_A, size=1, mode=0o644)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileRecord(path=["a"], sha256=H_A, size=1, mode=0o644)  # type: ignore[arg-type]

    def test_path_empty(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("")

    def test_path_absolute_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("/etc/passwd")

    def test_path_trailing_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("dir/")

    def test_path_dot_segments_rejected(self) -> None:
        for bad in ("../x", "a/../b", "./a", "a/./b", "a//b"):
            with self.subTest(path=bad):
                with self.assertRaises(DigestIndexError):
                    rec(bad)

    def test_path_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\\b")

    def test_path_control_character_rejected(self) -> None:
        for bad in ("a\nb", "a\tb", "a\x00b", "a\x7fb"):
            with self.subTest(path=repr(bad)):
                with self.assertRaises(DigestIndexError):
                    rec(bad)

    def test_sha256_type_and_format(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(path="a", sha256=None, size=1, mode=0o644)  # type: ignore[arg-type]
        for bad in ("", H_A[:-1], H_A.upper(), H_A + "0", "z" * 64):
            with self.subTest(sha=bad):
                with self.assertRaises(DigestIndexError):
                    FileRecord(path="a", sha256=bad, size=1, mode=0o644)

    def test_size_type_and_range(self) -> None:
        for bad in (True, 1.0, "1", None):
            with self.subTest(size=bad):
                with self.assertRaises(TypeError):
                    FileRecord(path="a", sha256=H_A, size=bad, mode=0o644)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            FileRecord(path="a", sha256=H_A, size=-1, mode=0o644)
        huge = FileRecord(path="a", sha256=H_A, size=10**30, mode=0o644)
        self.assertEqual(huge.size, 10**30)

    def test_mode_type_and_range(self) -> None:
        for bad in (True, 0.5, "644", None):
            with self.subTest(mode=bad):
                with self.assertRaises(TypeError):
                    FileRecord(path="a", sha256=H_A, size=1, mode=bad)  # type: ignore[arg-type]
        for bad in (-1, 0o10000, 10**30):
            with self.subTest(mode=bad):
                with self.assertRaises(DigestIndexError):
                    FileRecord(path="a", sha256=H_A, size=1, mode=bad)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        idx = DigestIndex(())
        self.assertEqual(len(idx), 0)
        self.assertIsNone(idx.get("a"))

    def test_entries_sorted_by_path(self) -> None:
        idx = DigestIndex((rec("b"), rec("a"), rec("a/z"), rec("a-b")))
        self.assertEqual([r.path for r in idx.entries], ["a", "a-b", "a/z", "b"])

    def test_order_independent_equality(self) -> None:
        one = DigestIndex((rec("a"), rec("b")))
        two = DigestIndex((rec("b"), rec("a")))
        self.assertEqual(one, two)

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("a"), rec("a", H_B)))

    def test_entries_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([rec("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex(None)  # type: ignore[arg-type]

    def test_entries_must_be_file_records(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(("a",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            DigestIndex((["a", H_A, 1, 0o644],))  # type: ignore[arg-type]

    def test_get(self) -> None:
        idx = DigestIndex((rec("a"),))
        self.assertEqual(idx.get("a"), rec("a"))
        self.assertIsNone(idx.get("b"))
        with self.assertRaises(TypeError):
            idx.get(None)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            idx.get("/a")


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"alpha\n", mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex(()))

    def test_records_path_size_digest_and_mode(self) -> None:
        self.write("pkg/a.txt", b"alpha\n", 0o600)
        self.write("b.txt", b"beta\n", 0o755)
        idx = build_index(str(self.root))
        self.assertEqual(
            idx.entries,
            (
                FileRecord("b.txt", hashlib.sha256(b"beta\n").hexdigest(), 5, 0o755),
                FileRecord("pkg/a.txt", H_A, 6, 0o600),
            ),
        )

    def test_accepts_pathlike(self) -> None:
        self.write("a.txt")
        self.assertEqual(len(build_index(self.root)), 1)

    def test_large_file_is_hashed_in_full(self) -> None:
        data = b"x" * ((1 << 16) * 3 + 7)
        self.write("big.bin", data)
        self.assertEqual(build_index(self.root).entries[0].sha256, hashlib.sha256(data).hexdigest())

    def test_empty_file(self) -> None:
        self.write("empty", b"")
        r = build_index(self.root).entries[0]
        self.assertEqual((r.size, r.sha256), (0, H_EMPTY))

    def test_ignore_none_and_empty_iterable_ignore_nothing(self) -> None:
        self.write("a.txt")
        self.assertEqual(len(build_index(self.root, None)), 1)
        self.assertEqual(len(build_index(self.root, [])), 1)

    def test_ignore_file_glob(self) -> None:
        self.write("keep.txt")
        self.write("skip.log")
        paths = [r.path for r in build_index(self.root, ["*.log"]).entries]
        self.assertEqual(paths, ["keep.txt"])

    def test_ignore_directory_name_skips_subtree(self) -> None:
        self.write("build/out/x.bin")
        self.write("src/build.py")
        paths = [r.path for r in build_index(self.root, ["build"]).entries]
        self.assertEqual(paths, ["src/build.py"])

    def test_ignore_pattern_matches_at_any_depth(self) -> None:
        self.write("a.pyc")
        self.write("pkg/b.pyc")
        self.write("pkg/c.py")
        paths = [r.path for r in build_index(self.root, ["*.pyc"]).entries]
        self.assertEqual(paths, ["pkg/c.py"])

    def test_ignored_nested_path(self) -> None:
        self.write("pkg/cache/x")
        self.write("pkg/y")
        paths = [r.path for r in build_index(self.root, ["pkg/cache"]).entries]
        self.assertEqual(paths, ["pkg/y"])

    def test_ignore_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, "*.log")  # type: ignore[arg-type]

    def test_ignore_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, [b"*.log"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            build_index(self.root, [None])  # type: ignore[list-item]

    def test_ignore_rejects_empty_or_control_pattern(self) -> None:
        for bad in ("", "a\nb"):
            with self.subTest(pattern=repr(bad)):
                with self.assertRaises(DigestIndexError):
                    build_index(self.root, [bad])

    def test_ignore_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, 5)  # type: ignore[arg-type]

    def test_root_type_checked(self) -> None:
        for bad in (None, 1, ["."]):
            with self.subTest(root=bad):
                with self.assertRaises(TypeError):
                    build_index(bad)  # type: ignore[arg-type]

    def test_root_must_exist_and_be_directory(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        f = self.write("file.txt")
        with self.assertRaises(DigestIndexError):
            build_index(f)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_rejected(self) -> None:
        self.write("target.txt")
        try:
            os.symlink(self.root / "target.txt", self.root / "link.txt")
        except OSError:
            self.skipTest("cannot create symlink")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_ignored_symlink_is_not_touched(self) -> None:
        self.write("target.txt")
        try:
            os.symlink(self.root / "target.txt", self.root / "link.txt")
        except OSError:
            self.skipTest("cannot create symlink")
        paths = [r.path for r in build_index(self.root, ["link.txt"]).entries]
        self.assertEqual(paths, ["target.txt"])

    def test_unreadable_file_reports_path_only(self) -> None:
        self.write("secret.txt")
        with mock.patch(
            "repo_ready.d29a_digest_index_090._hash_file", side_effect=OSError("denied")
        ):
            with self.assertRaises(DigestIndexError) as ctx:
                build_index(self.root)
        self.assertIn("secret.txt", str(ctx.exception))
        self.assertNotIn("denied", str(ctx.exception))

    def test_output_is_deterministic(self) -> None:
        for name in ("z", "m/a", "a", "m/b"):
            self.write(name, name.encode())
        self.assertEqual(build_index(self.root), build_index(self.root))
        self.assertEqual(
            [r.path for r in build_index(self.root).entries], ["a", "m/a", "m/b", "z"]
        )


class TestCanonicalDigest(unittest.TestCase):
    def test_empty_index_bytes_and_digest(self) -> None:
        self.assertEqual(canonical_bytes(DigestIndex(())), b"")
        self.assertEqual(index_digest(DigestIndex(())), H_EMPTY)

    def test_canonical_line_format(self) -> None:
        idx = DigestIndex((rec("b", H_B, 5, 0o755), rec("a", H_A, 6, 0o644)))
        self.assertEqual(
            canonical_bytes(idx),
            f"644 6 {H_A} a\n755 5 {H_B} b\n".encode(),
        )

    def test_digest_is_order_independent_and_stable(self) -> None:
        one = DigestIndex((rec("a"), rec("b", H_B)))
        two = DigestIndex((rec("b", H_B), rec("a")))
        self.assertEqual(index_digest(one), index_digest(two))
        self.assertEqual(len(index_digest(one)), 64)

    def test_digest_changes_with_each_field(self) -> None:
        base = index_digest(DigestIndex((rec("a"),)))
        variants = [
            DigestIndex((rec("b"),)),
            DigestIndex((rec("a", H_B),)),
            DigestIndex((rec("a", size=7),)),
            DigestIndex((rec("a", mode=0o600),)),
        ]
        for v in variants:
            with self.subTest(v=v):
                self.assertNotEqual(index_digest(v), base)

    def test_digest_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            index_digest([])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            canonical_bytes(None)  # type: ignore[arg-type]


class TestModeViolations(unittest.TestCase):
    def test_reports_sorted_disallowed_paths(self) -> None:
        idx = DigestIndex((rec("a", mode=0o644), rec("b", mode=0o777), rec("c", mode=0o600)))
        self.assertEqual(find_mode_violations(idx, [0o644, 0o600]), ("b",))

    def test_empty_allowed_flags_everything(self) -> None:
        idx = DigestIndex((rec("a"), rec("b")))
        self.assertEqual(find_mode_violations(idx, []), ("a", "b"))

    def test_empty_index_has_no_violations(self) -> None:
        self.assertEqual(find_mode_violations(DigestIndex(()), [0o644]), ())

    def test_allowed_modes_type_checked(self) -> None:
        idx = DigestIndex((rec("a"),))
        with self.assertRaises(TypeError):
            find_mode_violations(idx, "644")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_mode_violations(idx, [True])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            find_mode_violations(idx, [0.5])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            find_mode_violations(idx, None)  # type: ignore[arg-type]

    def test_allowed_modes_range_checked(self) -> None:
        idx = DigestIndex((rec("a"),))
        with self.assertRaises(DigestIndexError):
            find_mode_violations(idx, [0o10000])
        with self.assertRaises(DigestIndexError):
            find_mode_violations(idx, [-1])

    def test_index_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            find_mode_violations(("a",), [0o644])  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical(self) -> None:
        idx = DigestIndex((rec("a"), rec("b", H_B)))
        d = diff_indexes(idx, idx)
        self.assertEqual(d, IndexDiff((), (), (), (), ()))
        self.assertTrue(d.identical)

    def test_both_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(()), DigestIndex(())).identical)

    def test_added_and_removed(self) -> None:
        old = DigestIndex((rec("gone", H_B),))
        new = DigestIndex((rec("fresh", H_C),))
        d = diff_indexes(old, new)
        self.assertEqual(d.added, ("fresh",))
        self.assertEqual(d.removed, ("gone",))
        self.assertEqual(d.renamed, ())
        self.assertFalse(d.identical)

    def test_modified_content(self) -> None:
        d = diff_indexes(DigestIndex((rec("a"),)), DigestIndex((rec("a", H_B),)))
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, ())
        self.assertEqual((d.added, d.removed, d.renamed), ((), (), ()))

    def test_mode_changed_only(self) -> None:
        d = diff_indexes(DigestIndex((rec("a", mode=0o644),)), DigestIndex((rec("a", mode=0o755),)))
        self.assertEqual(d.modified, ())
        self.assertEqual(d.mode_changed, (ModeChange("a", 0o644, 0o755),))

    def test_content_and_mode_changed_together(self) -> None:
        d = diff_indexes(
            DigestIndex((rec("a", H_A, mode=0o644),)),
            DigestIndex((rec("a", H_B, mode=0o600),)),
        )
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, (ModeChange("a", 0o644, 0o600),))

    def test_rename_is_paired_by_digest(self) -> None:
        old = DigestIndex((rec("old/name.txt", H_A),))
        new = DigestIndex((rec("new/name.txt", H_A),))
        d = diff_indexes(old, new)
        self.assertEqual(
            d.renamed,
            (RenamePair("old/name.txt", "new/name.txt", H_A, 0o644, 0o644),),
        )
        self.assertEqual((d.added, d.removed, d.modified), ((), (), ()))
        self.assertFalse(d.identical)

    def test_rename_with_mode_change_reports_both_modes(self) -> None:
        d = diff_indexes(
            DigestIndex((rec("a", H_A, mode=0o644),)),
            DigestIndex((rec("b", H_A, mode=0o755),)),
        )
        self.assertEqual(d.renamed, (RenamePair("a", "b", H_A, 0o644, 0o755),))
        self.assertEqual(d.mode_changed, ())

    def test_ambiguous_rename_pairs_in_sorted_order(self) -> None:
        old = DigestIndex((rec("x1", H_A), rec("x2", H_A)))
        new = DigestIndex((rec("y1", H_A),))
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("x1", "y1", H_A, 0o644, 0o644),))
        self.assertEqual(d.removed, ("x2",))
        self.assertEqual(d.added, ())

    def test_multiple_renames_are_sorted(self) -> None:
        old = DigestIndex((rec("p", H_A), rec("q", H_B)))
        new = DigestIndex((rec("s", H_B), rec("r", H_A)))
        d = diff_indexes(old, new)
        self.assertEqual(
            [(p.old_path, p.new_path) for p in d.renamed],
            [("p", "r"), ("q", "s")],
        )

    def test_same_path_is_not_a_rename(self) -> None:
        d = diff_indexes(DigestIndex((rec("a", H_A),)), DigestIndex((rec("a", H_A, mode=0o600),)))
        self.assertEqual(d.renamed, ())

    def test_rename_plus_modification(self) -> None:
        old = DigestIndex((rec("a", H_A), rec("keep", H_B)))
        new = DigestIndex((rec("b", H_A), rec("keep", H_C)))
        d = diff_indexes(old, new)
        self.assertEqual([p.old_path for p in d.renamed], ["a"])
        self.assertEqual(d.modified, ("keep",))
        self.assertEqual((d.added, d.removed), ((), ()))

    def test_diff_is_deterministic(self) -> None:
        old = DigestIndex((rec("m", H_A), rec("a", H_B), rec("z", H_C)))
        new = DigestIndex((rec("n", H_A), rec("b", H_C)))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))
        d = diff_indexes(old, new)
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ("a",))

    def test_type_checked(self) -> None:
        idx = DigestIndex(())
        with self.assertRaises(TypeError):
            diff_indexes(None, idx)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(idx, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes({}, {})  # type: ignore[arg-type]


class TestEndToEnd(unittest.TestCase):
    def test_build_and_diff_real_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"alpha\n")
            (root / "cache.pyc").write_bytes(b"junk")
            before = build_index(root, ["*.pyc"])
            (root / "a.txt").rename(root / "renamed.txt")
            after = build_index(root, ["*.pyc"])
            d = diff_indexes(before, after)
            self.assertEqual([p.old_path for p in d.renamed], ["a.txt"])
            self.assertEqual([p.new_path for p in d.renamed], ["renamed.txt"])
            self.assertNotEqual(index_digest(before), index_digest(after))


if __name__ == "__main__":
    unittest.main()
