import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_130 import (
    DigestIndex,
    DigestIndexError,
    FileRecord,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    parse_index,
    render_index,
)

H_A = hashlib.sha256(b"alpha\n").hexdigest()
H_B = hashlib.sha256(b"beta\n").hexdigest()
H_E = hashlib.sha256(b"").hexdigest()


def rec(path: str, digest: str = H_A, mode: int = 0o644) -> FileRecord:
    return FileRecord(path, digest, mode)


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put(self, rel: str, data: bytes = b"alpha\n", mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path


class TestFileRecord(unittest.TestCase):
    def test_valid_record(self) -> None:
        r = rec("a/b.txt", H_B, 0o755)
        self.assertEqual((r.path, r.sha256, r.mode), ("a/b.txt", H_B, 0o755))

    def test_frozen(self) -> None:
        r = rec("a")
        with self.assertRaises(Exception):
            r.path = "b"  # type: ignore[misc]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord(b"a", H_A, 0o644)  # type: ignore[arg-type]

    def test_path_must_not_be_empty(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("")

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("/etc/passwd")

    def test_dot_dot_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a/../b")

    def test_dot_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("./a")

    def test_empty_component_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a//b")

    def test_trailing_slash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a/")

    def test_backslash_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\\b")

    def test_newline_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\nb")

    def test_nul_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\x00b")

    def test_non_utf8_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a\udcff")

    def test_digest_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileRecord("a", bytes.fromhex(H_A), 0o644)  # type: ignore[arg-type]

    def test_digest_uppercase_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", H_A.upper())

    def test_digest_wrong_length_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", H_A[:-1])

    def test_digest_non_hex_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", "g" * 64)

    def test_digest_trailing_newline_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", H_A + "\n")

    def test_mode_zero_accepted(self) -> None:
        self.assertEqual(rec("a", mode=0).mode, 0)

    def test_mode_max_accepted(self) -> None:
        self.assertEqual(rec("a", mode=0o7777).mode, 0o7777)

    def test_mode_above_max_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=0o10000)

    def test_mode_negative_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=-1)

    def test_mode_huge_int_rejected_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            rec("a", mode=10**100)

    def test_mode_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rec("a", mode=True)  # type: ignore[arg-type]

    def test_mode_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rec("a", mode="644")  # type: ignore[arg-type]

    def test_mode_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rec("a", mode=420.0)  # type: ignore[arg-type]


class TestDigestIndexModel(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(DigestIndex().records, ())
        self.assertEqual(DigestIndex([]).records, ())

    def test_records_sorted_by_path(self) -> None:
        index = DigestIndex([rec("b"), rec("a"), rec("a/z")])
        self.assertEqual(index.paths(), ("a", "a/z", "b"))

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([rec("a"), rec("a", H_B)])

    def test_records_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex(rec("a"))  # type: ignore[arg-type]

    def test_records_must_be_file_records(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([("a", H_A, 0o644)])  # type: ignore[list-item]

    def test_record_list_inside_list_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            DigestIndex([["a", H_A, 0o644]])  # type: ignore[list-item]

    def test_get_found_and_missing(self) -> None:
        index = DigestIndex([rec("a")])
        self.assertEqual(index.get("a"), rec("a"))
        self.assertIsNone(index.get("b"))

    def test_get_validates_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex().get("../x")
        with self.assertRaises(TypeError):
            DigestIndex().get(None)  # type: ignore[arg-type]


class TestBuildIndex(TempTree):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root).records, ())

    def test_records_regular_files(self) -> None:
        self.put("b.txt", b"beta\n")
        self.put("sub/a.txt", b"alpha\n")
        index = build_index(self.root)
        self.assertEqual(index.paths(), ("b.txt", "sub/a.txt"))
        self.assertEqual(index.get("sub/a.txt"), rec("sub/a.txt", H_A, stat.S_IMODE(os.stat(self.root / "sub/a.txt").st_mode)))
        self.assertEqual(index.get("b.txt").sha256, H_B)  # type: ignore[union-attr]

    def test_empty_file_digest(self) -> None:
        self.put("empty", b"")
        self.assertEqual(build_index(self.root).get("empty").sha256, H_E)  # type: ignore[union-attr]

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        self.put("big", data)
        self.assertEqual(build_index(self.root).get("big").sha256, hashlib.sha256(data).hexdigest())  # type: ignore[union-attr]

    def test_mode_recorded(self) -> None:
        self.put("run.sh", mode=0o750)
        self.put("plain", mode=0o600)
        index = build_index(self.root)
        self.assertEqual(index.get("run.sh").mode, 0o750)  # type: ignore[union-attr]
        self.assertEqual(index.get("plain").mode, 0o600)  # type: ignore[union-attr]

    def test_symlinks_skipped(self) -> None:
        self.put("real.txt")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        os.symlink(self.root, self.root / "loop")
        self.assertEqual(build_index(self.root).paths(), ("real.txt",))

    def test_ignore_by_basename_at_any_depth(self) -> None:
        self.put("keep.py")
        self.put("pkg/mod.pyc")
        self.put("pkg/deep/x.pyc")
        self.assertEqual(build_index(self.root, ignore=["*.pyc"]).paths(), ("keep.py",))

    def test_ignore_directory_name_prunes_subtree(self) -> None:
        self.put("src/a.py")
        self.put("node_modules/x/y.js")
        self.put("pkg/node_modules/z.js")
        self.assertEqual(build_index(self.root, ignore=["node_modules"]).paths(), ("src/a.py",))

    def test_ignore_full_relative_path_glob(self) -> None:
        self.put("docs/a.md")
        self.put("docs/deep/b.md")
        self.put("other/c.md")
        self.assertEqual(build_index(self.root, ignore=["docs/*"]).paths(), ("other/c.md",))

    def test_ignore_is_case_sensitive(self) -> None:
        self.put("A.PYC")
        self.assertEqual(build_index(self.root, ignore=["*.pyc"]).paths(), ("A.PYC",))

    def test_ignore_accepts_any_iterable(self) -> None:
        self.put("a.log")
        self.put("b.txt")
        self.assertEqual(build_index(self.root, ignore=(p for p in ["*.log"])).paths(), ("b.txt",))

    def test_ignore_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore="*.pyc")  # type: ignore[arg-type]

    def test_ignore_non_str_pattern_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=[b"*.pyc"])  # type: ignore[list-item]

    def test_ignore_empty_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])

    def test_ignore_nul_pattern_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["a\x00"])

    def test_ignore_not_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(self.root, ignore=5)  # type: ignore[arg-type]

    def test_root_accepts_pathlike_and_str(self) -> None:
        self.put("a.txt")
        self.assertEqual(build_index(str(self.root)).paths(), ("a.txt",))
        self.assertEqual(build_index(self.root).paths(), ("a.txt",))

    def test_root_missing_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_root_is_file_rejected(self) -> None:
        f = self.put("a.txt")
        with self.assertRaises(DigestIndexError):
            build_index(f)

    def test_root_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_index(42)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_index(None)  # type: ignore[arg-type]

    def test_build_is_deterministic(self) -> None:
        for name in ["z", "a/b", "a/a", "m"]:
            self.put(name)
        self.assertEqual(build_index(self.root), build_index(self.root))

    def test_unreadable_file_raises_index_error(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("root can read mode-000 files")
        p = self.put("secret", mode=0o000)
        self.addCleanup(os.chmod, p, 0o644)
        with self.assertRaises(DigestIndexError):
            build_index(self.root)


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        d = diff_indexes(DigestIndex(), DigestIndex())
        self.assertEqual(d, IndexDiff((), (), (), (), ()))
        self.assertTrue(d.identical)

    def test_added_and_removed_with_different_digests(self) -> None:
        old = DigestIndex([rec("gone", H_B)])
        new = DigestIndex([rec("fresh", H_A)])
        d = diff_indexes(old, new)
        self.assertEqual(d.removed, ("gone",))
        self.assertEqual(d.added, ("fresh",))
        self.assertEqual(d.renamed, ())

    def test_same_digest_becomes_rename_not_add_remove(self) -> None:
        d = diff_indexes(DigestIndex([rec("gone", H_B)]), DigestIndex([rec("fresh", H_B)]))
        self.assertEqual(d.renamed, (RenamePair("gone", "fresh", H_B),))
        self.assertEqual((d.added, d.removed), ((), ()))

    def test_added_with_new_content(self) -> None:
        d = diff_indexes(DigestIndex(), DigestIndex([rec("x", H_A)]))
        self.assertEqual(d.added, ("x",))
        self.assertEqual(d.removed, ())
        self.assertFalse(d.identical)

    def test_removed_only(self) -> None:
        d = diff_indexes(DigestIndex([rec("x", H_A)]), DigestIndex())
        self.assertEqual(d.removed, ("x",))
        self.assertEqual(d.added, ())

    def test_modified_content(self) -> None:
        d = diff_indexes(DigestIndex([rec("x", H_A)]), DigestIndex([rec("x", H_B)]))
        self.assertEqual(d.modified, ("x",))
        self.assertEqual(d.mode_changed, ())
        self.assertEqual(d.renamed, ())

    def test_mode_changed_only(self) -> None:
        d = diff_indexes(DigestIndex([rec("x", H_A, 0o644)]), DigestIndex([rec("x", H_A, 0o755)]))
        self.assertEqual(d.mode_changed, ("x",))
        self.assertEqual(d.modified, ())
        self.assertFalse(d.identical)

    def test_content_and_mode_both_changed(self) -> None:
        d = diff_indexes(DigestIndex([rec("x", H_A, 0o644)]), DigestIndex([rec("x", H_B, 0o600)]))
        self.assertEqual(d.modified, ("x",))
        self.assertEqual(d.mode_changed, ("x",))

    def test_rename_pairs_by_digest(self) -> None:
        old = DigestIndex([rec("old/name.txt", H_A)])
        new = DigestIndex([rec("new/name.txt", H_A)])
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("old/name.txt", "new/name.txt", H_A),))
        self.assertEqual((d.added, d.removed), ((), ()))

    def test_rename_is_one_to_one_in_sorted_order(self) -> None:
        old = DigestIndex([rec("b", H_A), rec("a", H_A)])
        new = DigestIndex([rec("y", H_A), rec("x", H_A), rec("z", H_A)])
        d = diff_indexes(old, new)
        self.assertEqual(
            d.renamed,
            (RenamePair("a", "x", H_A), RenamePair("b", "y", H_A)),
        )
        self.assertEqual(d.added, ("z",))
        self.assertEqual(d.removed, ())

    def test_unpaired_extra_removed_stays_removed(self) -> None:
        old = DigestIndex([rec("a", H_A), rec("b", H_A)])
        new = DigestIndex([rec("c", H_A)])
        d = diff_indexes(old, new)
        self.assertEqual(d.renamed, (RenamePair("a", "c", H_A),))
        self.assertEqual(d.removed, ("b",))

    def test_rename_not_paired_across_digests(self) -> None:
        d = diff_indexes(DigestIndex([rec("a", H_A)]), DigestIndex([rec("b", H_B)]))
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.removed, ("a",))
        self.assertEqual(d.added, ("b",))

    def test_empty_files_pair_as_renames(self) -> None:
        d = diff_indexes(DigestIndex([rec("e1", H_E)]), DigestIndex([rec("e2", H_E)]))
        self.assertEqual(d.renamed, (RenamePair("e1", "e2", H_E),))

    def test_diff_is_deterministic(self) -> None:
        old = DigestIndex([rec("p", H_A), rec("q", H_B)])
        new = DigestIndex([rec("r", H_A), rec("s", H_B), rec("q", H_A)])
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(DigestIndex(), None)  # type: ignore[arg-type]


class TestRenderAndParse(unittest.TestCase):
    def test_render_empty(self) -> None:
        self.assertEqual(render_index(DigestIndex()), "")

    def test_render_format(self) -> None:
        index = DigestIndex([rec("b", H_B, 0o755), rec("a", H_A, 0o644)])
        self.assertEqual(
            render_index(index),
            f"{H_A}  0644  a\n{H_B}  0755  b\n",
        )

    def test_round_trip(self) -> None:
        index = DigestIndex([rec("a/b c.txt", H_A, 0o600), rec("z", H_E, 0o7777)])
        self.assertEqual(parse_index(render_index(index)), index)

    def test_parse_empty(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_parse_requires_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  a")

    def test_parse_rejects_short_line(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A} 0644 a\n")

    def test_parse_rejects_bad_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A.upper()}  0644  a\n")

    def test_parse_rejects_bad_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  644  a\n")
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0648  a\n")

    def test_parse_rejects_unsafe_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  ../a\n")

    def test_parse_rejects_unsorted(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  b\n{H_A}  0644  a\n")

    def test_parse_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  a\n{H_B}  0644  a\n")

    def test_parse_rejects_blank_line(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  a\n\n")

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_index(b"")  # type: ignore[arg-type]

    def test_render_rejects_non_index(self) -> None:
        with self.assertRaises(TypeError):
            render_index([rec("a")])  # type: ignore[arg-type]


class TestEndToEnd(TempTree):
    def test_build_then_diff_detects_rename_and_mode(self) -> None:
        self.put("old.txt", b"alpha\n")
        self.put("tool.sh", b"beta\n", mode=0o644)
        before = build_index(self.root, ignore=["*.log"])
        os.rename(self.root / "old.txt", self.root / "new.txt")
        os.chmod(self.root / "tool.sh", 0o755)
        self.put("debug.log", b"noise")
        after = build_index(self.root, ignore=["*.log"])
        d = diff_indexes(before, after)
        self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt", H_A),))
        self.assertEqual(d.mode_changed, ("tool.sh",))
        self.assertEqual((d.added, d.removed, d.modified), ((), (), ()))


if __name__ == "__main__":
    unittest.main()
