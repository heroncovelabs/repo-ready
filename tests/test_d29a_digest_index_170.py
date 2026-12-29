import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_170 import (
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    parse_index,
    validate_relpath,
)

SHA_A = hashlib.sha256(b"alpha\n").hexdigest()
SHA_B = hashlib.sha256(b"beta\n").hexdigest()
SHA_C = hashlib.sha256(b"gamma\n").hexdigest()


def rec(path: str = "a.txt", sha: str = SHA_A, size: int = 6, mode: int = 0o644) -> FileRecord:
    return FileRecord(path, sha, size, mode)


class TempTree(unittest.TestCase):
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


class TestFileRecord(unittest.TestCase):
    def test_valid_record_fields(self) -> None:
        record = rec("src/app.py", SHA_B, 12, 0o755)
        self.assertEqual((record.path, record.sha256, record.size, record.mode),
                         ("src/app.py", SHA_B, 12, 0o755))

    def test_boundary_values_accepted(self) -> None:
        self.assertEqual(rec(size=0, mode=0).size, 0)
        self.assertEqual(rec(mode=0o7777).mode, 0o7777)
        big = 10**30
        self.assertEqual(rec(size=big).size, big)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rec().size = 1  # type: ignore[misc]

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(b"a.txt", SHA_A, 1, 0o644)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileRecord(["a.txt"], SHA_A, 1, 0o644)  # type: ignore[arg-type]

    def test_rejects_bad_paths(self) -> None:
        for bad in ["", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\x00b", "a\x7fb"]:
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                rec(bad)

    def test_rejects_non_utf8_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("bad\udcff.txt")

    def test_rejects_non_str_sha(self) -> None:
        with self.assertRaises(TypeError):
            rec(sha=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rec(sha=[SHA_A])  # type: ignore[arg-type]

    def test_rejects_malformed_sha(self) -> None:
        for bad in ["", SHA_A[:-1], SHA_A + "0", SHA_A.upper(), "g" * 64, " " + SHA_A[1:]]:
            with self.subTest(sha=bad), self.assertRaises(DigestIndexError):
                rec(sha=bad)

    def test_rejects_bool_size_and_mode(self) -> None:
        with self.assertRaises(TypeError):
            rec(size=True)
        with self.assertRaises(TypeError):
            rec(mode=False)

    def test_rejects_float_size_and_mode(self) -> None:
        with self.assertRaises(TypeError):
            rec(size=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            rec(mode=420.0)  # type: ignore[arg-type]

    def test_rejects_huge_int_without_overflow(self) -> None:
        huge = 10**400
        with self.assertRaises(DigestIndexError):
            rec(mode=huge)
        with self.assertRaises(DigestIndexError):
            rec(mode=-huge)
        self.assertEqual(rec(size=huge).size, huge)

    def test_rejects_negative_size_and_out_of_range_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec(size=-1)
        for bad in (-1, 0o10000, 0o100644):
            with self.subTest(mode=bad), self.assertRaises(DigestIndexError):
                rec(mode=bad)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex(())
        self.assertEqual(len(index), 0)
        self.assertEqual(index.to_text(), "")
        self.assertEqual(index.digest(), hashlib.sha256(b"").hexdigest())

    def test_entries_sorted_by_path_regardless_of_input_order(self) -> None:
        one = DigestIndex((rec("b"), rec("a"), rec("a/z")))
        two = DigestIndex([rec("a/z"), rec("a"), rec("b")])
        self.assertEqual([r.path for r in one.entries], ["a", "a/z", "b"])
        self.assertEqual(one, two)
        self.assertEqual(one.digest(), two.digest())

    def test_sort_is_codepoint_order(self) -> None:
        index = DigestIndex((rec("é"), rec("Z"), rec("a")))
        self.assertEqual([r.path for r in index.entries], ["Z", "a", "é"])

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((rec("a"), rec("a", SHA_B)))

    def test_entries_must_be_list_or_tuple(self) -> None:
        for bad in (None, "a", {rec("a")}, rec("a")):
            with self.subTest(entries=type(bad).__name__), self.assertRaises(TypeError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_entries_must_hold_file_records(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([["a", SHA_A, 1, 0o644]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            DigestIndex((None,))  # type: ignore[arg-type]

    def test_to_text_canonical_format(self) -> None:
        index = DigestIndex((rec("b.txt", SHA_B, 5, 0o755), rec("a.txt", SHA_A, 6, 0o644)))
        self.assertEqual(
            index.to_text(),
            f"{SHA_A} 0644 6 a.txt\n{SHA_B} 0755 5 b.txt\n",
        )

    def test_path_with_spaces_is_kept_whole(self) -> None:
        index = DigestIndex((rec("my file 1.txt"),))
        self.assertEqual(parse_index(index.to_text()), index)

    def test_digest_is_sha256_of_text(self) -> None:
        index = DigestIndex((rec("a.txt"),))
        expected = hashlib.sha256(index.to_text().encode()).hexdigest()
        self.assertEqual(index.digest(), expected)

    def test_digest_changes_with_mode(self) -> None:
        self.assertNotEqual(
            DigestIndex((rec(mode=0o644),)).digest(),
            DigestIndex((rec(mode=0o755),)).digest(),
        )

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            DigestIndex(()).entries = ()  # type: ignore[misc]


class TestParseIndex(unittest.TestCase):
    def test_round_trip(self) -> None:
        index = DigestIndex((rec("a", SHA_A, 6, 0o600), rec("d/b", SHA_B, 5, 0o755)))
        self.assertEqual(parse_index(index.to_text()), index)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex(()))

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"", 1, ["x"]):
            with self.subTest(value=type(bad).__name__), self.assertRaises(TypeError):
                parse_index(bad)  # type: ignore[arg-type]

    def test_requires_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A} 0644 6 a.txt")

    def test_rejects_wrong_field_count(self) -> None:
        for line in [f"{SHA_A} 0644 6\n", f"{SHA_A}\n", "\n"]:
            with self.subTest(line=line), self.assertRaises(DigestIndexError):
                parse_index(line)

    def test_rejects_bad_mode_field(self) -> None:
        for mode in ["644", "00644", "0o644", "0648", "-644"]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                parse_index(f"{SHA_A} {mode} 6 a.txt\n")

    def test_rejects_bad_size_field(self) -> None:
        for size in ["", "-1", "+1", "01", "1.0", "x"]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                parse_index(f"{SHA_A} 0644 {size} a.txt\n")

    def test_rejects_bad_sha_and_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A.upper()} 0644 6 a.txt\n")
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A} 0644 6 ../a.txt\n")

    def test_rejects_duplicate_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A} 0644 6 a\n{SHA_B} 0644 5 a\n")

    def test_error_names_line_number(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(f"{SHA_A} 0644 6 a\nbroken\n")

    def test_blank_line_in_middle_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{SHA_A} 0644 6 a\n\n{SHA_B} 0644 5 b\n")


class TestValidateRelpath(unittest.TestCase):
    def test_accepts_nested_relative_path(self) -> None:
        self.assertEqual(validate_relpath("a/b/c.txt"), "a/b/c.txt")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_relpath(None)  # type: ignore[arg-type]

    def test_rejects_dot_components(self) -> None:
        for bad in ("a/./b", "a/../b", "./"):
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                validate_relpath(bad)


class TestBuildIndex(TempTree):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex(()))

    def test_indexes_nested_files(self) -> None:
        self.write("a.txt", b"alpha\n")
        self.write("sub/deep/b.txt", b"beta\n")
        index = build_index(self.root)
        self.assertEqual(
            [(r.path, r.sha256, r.size) for r in index.entries],
            [("a.txt", SHA_A, 6), ("sub/deep/b.txt", SHA_B, 5)],
        )

    def test_records_permission_bits(self) -> None:
        self.write("run.sh", b"alpha\n", mode=0o755)
        self.write("plain.txt", b"alpha\n", mode=0o600)
        modes = {r.path: r.mode for r in build_index(self.root).entries}
        self.assertEqual(modes, {"run.sh": 0o755, "plain.txt": 0o600})

    def test_empty_file(self) -> None:
        self.write("empty", b"")
        record = build_index(self.root).entries[0]
        self.assertEqual((record.size, record.sha256), (0, hashlib.sha256(b"").hexdigest()))

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.write("big.bin", data)
        record = build_index(self.root).entries[0]
        self.assertEqual(record.size, len(data))
        self.assertEqual(record.sha256, hashlib.sha256(data).hexdigest())

    def test_deterministic_across_builds(self) -> None:
        self.write("z.txt")
        self.write("a/y.txt", b"beta\n")
        self.assertEqual(build_index(self.root).digest(), build_index(str(self.root)).digest())

    def test_accepts_str_and_pathlike(self) -> None:
        self.write("a.txt")
        self.assertEqual(build_index(str(self.root)), build_index(self.root))

    def test_ignore_by_basename_glob(self) -> None:
        self.write("keep.py")
        self.write("junk.pyc")
        self.write("pkg/mod.pyc")
        paths = [r.path for r in build_index(self.root, ignore=["*.pyc"]).entries]
        self.assertEqual(paths, ["keep.py"])

    def test_ignore_directory_prunes_subtree(self) -> None:
        self.write("build/out/x.txt")
        self.write("src/x.txt")
        paths = [r.path for r in build_index(self.root, ignore=("build",)).entries]
        self.assertEqual(paths, ["src/x.txt"])

    def test_ignore_full_relative_path_glob(self) -> None:
        self.write("docs/a.md")
        self.write("docs/a.txt")
        self.write("other/a.md")
        paths = [r.path for r in build_index(self.root, ignore=["docs/*.md"]).entries]
        self.assertEqual(paths, ["docs/a.txt", "other/a.md"])

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.md")
        paths = [r.path for r in build_index(self.root, ignore=["*.MD"]).entries]
        self.assertEqual(paths, ["README.md"])

    def test_ignore_accepts_any_iterable(self) -> None:
        self.write("a.log")
        self.write("a.txt")
        self.assertEqual(
            [r.path for r in build_index(self.root, ignore=(p for p in ["*.log"])).entries],
            ["a.txt"],
        )

    def test_ignore_is_not_applied_when_empty(self) -> None:
        self.write(".hidden")
        self.assertEqual(len(build_index(self.root, ignore=())), 1)

    def test_ignore_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.pyc")

    def test_ignore_rejects_non_iterable_and_non_str_items(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[["*.pyc"]])  # type: ignore[list-item]

    def test_ignore_rejects_empty_or_control_pattern(self) -> None:
        for bad in ("", "a\nb", "a\\b"):
            with self.subTest(pattern=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=[bad])

    def test_root_type_checked(self) -> None:
        for bad in (None, 1, b"/tmp"):
            with self.subTest(root=repr(bad)), self.assertRaises(TypeError):
                build_index(bad)  # type: ignore[arg-type]

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_root_must_be_directory(self) -> None:
        path = self.write("file.txt")
        with self.assertRaises(DigestIndexError):
            build_index(path)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_skipped(self) -> None:
        target = self.write("real.txt")
        try:
            os.symlink(target, self.root / "link.txt")
        except OSError:
            self.skipTest("cannot create symlinks")
        self.assertEqual([r.path for r in build_index(self.root).entries], ["real.txt"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unsupported")
    def test_fifos_are_skipped(self) -> None:
        self.write("a.txt")
        try:
            os.mkfifo(self.root / "pipe")
        except OSError:
            self.skipTest("cannot create fifos")
        self.assertEqual([r.path for r in build_index(self.root).entries], ["a.txt"])

    def test_invalid_filename_rejected(self) -> None:
        self.write("bad\\name.txt")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)


class TestDiffIndexes(TempTree):
    def test_identical_indexes_are_clean(self) -> None:
        index = DigestIndex((rec("a"),))
        diff = diff_indexes(index, index)
        self.assertTrue(diff.is_clean)
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))

    def test_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(()), DigestIndex(())).is_clean)

    def test_added_and_removed(self) -> None:
        old = DigestIndex((rec("gone", SHA_A),))
        new = DigestIndex((rec("new", SHA_B),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertFalse(diff.is_clean)

    def test_added_only_and_removed_only(self) -> None:
        self.assertEqual(diff_indexes(DigestIndex(()), DigestIndex((rec("x"),))).added, ("x",))
        self.assertEqual(diff_indexes(DigestIndex((rec("x"),)), DigestIndex(())).removed, ("x",))

    def test_modified_content(self) -> None:
        diff = diff_indexes(DigestIndex((rec("a", SHA_A),)), DigestIndex((rec("a", SHA_B),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.mode_changed, ())

    def test_mode_only_change_is_reported_as_mode_change(self) -> None:
        diff = diff_indexes(DigestIndex((rec("a", mode=0o644),)),
                            DigestIndex((rec("a", mode=0o755),)))
        self.assertEqual(diff.mode_changed, ("a",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.is_clean)

    def test_content_and_mode_change_reported_in_both(self) -> None:
        diff = diff_indexes(DigestIndex((rec("a", SHA_A, 6, 0o644),)),
                            DigestIndex((rec("a", SHA_B, 5, 0o600),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_pairs_identical_content(self) -> None:
        old = DigestIndex((rec("old/name.txt", SHA_A),))
        new = DigestIndex((rec("new/name.txt", SHA_A),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.txt", "new/name.txt", SHA_A, False),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_with_mode_change_flagged(self) -> None:
        old = DigestIndex((rec("a", SHA_A, 6, 0o644),))
        new = DigestIndex((rec("b", SHA_A, 6, 0o755),))
        self.assertEqual(diff_indexes(old, new).renamed,
                         (RenamePair("a", "b", SHA_A, True),))

    def test_rename_pairing_is_deterministic_in_path_order(self) -> None:
        old = DigestIndex((rec("z-old", SHA_A), rec("a-old", SHA_A)))
        new = DigestIndex((rec("m-new", SHA_A), rec("b-new", SHA_A)))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a-old", "b-new", SHA_A, False), RenamePair("z-old", "m-new", SHA_A, False)),
        )
        self.assertEqual(diff, diff_indexes(old, new))

    def test_unpaired_duplicates_stay_added_or_removed(self) -> None:
        old = DigestIndex((rec("a", SHA_A),))
        new = DigestIndex((rec("b", SHA_A), rec("c", SHA_A)))
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.renamed), 1)
        self.assertEqual(diff.added, ("c",))

    def test_no_rename_for_different_content(self) -> None:
        diff = diff_indexes(DigestIndex((rec("a", SHA_A),)), DigestIndex((rec("b", SHA_C),)))
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_rejects_non_index_arguments(self) -> None:
        index = DigestIndex(())
        for bad in (None, [], "x", {}):
            with self.subTest(value=repr(bad)), self.assertRaises(TypeError):
                diff_indexes(bad, index)  # type: ignore[arg-type]
            with self.subTest(value=repr(bad)), self.assertRaises(TypeError):
                diff_indexes(index, bad)  # type: ignore[arg-type]

    def test_end_to_end_with_trees(self) -> None:
        self.write("a.txt", b"alpha\n", mode=0o644)
        self.write("b.txt", b"beta\n", mode=0o644)
        before = build_index(self.root)
        (self.root / "a.txt").rename(self.root / "renamed.txt")
        self.write("b.txt", b"gamma\n")
        os.chmod(self.root / "renamed.txt", 0o600)
        diff = diff_indexes(before, build_index(self.root))
        self.assertEqual(
            diff.renamed, (RenamePair("a.txt", "renamed.txt", SHA_A, True),)
        )
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.modified, ("b.txt",))
        self.assertEqual(diff.mode_changed, ())


if __name__ == "__main__":
    unittest.main()
