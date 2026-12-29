import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d29a_digest_index_060 import (
    CHUNK_SIZE,
    DigestIndex,
    DigestIndexError,
    FileDigest,
    FilePair,
    IndexDiff,
    RenamePair,
    build_index_from_bytes,
    build_index_from_directory,
    digest_bytes,
    diff_indexes,
    parse_index,
    render_index,
)

H_A = digest_bytes(b"alpha")
H_B = digest_bytes(b"beta")
H_C = digest_bytes(b"gamma")


def fd(path: str = "a.txt", digest: str = H_A, size: int = 5, mode: int = 0o644) -> FileDigest:
    return FileDigest(path=path, digest=digest, size=size, mode=mode)


class TestDigestBytes(unittest.TestCase):
    def test_matches_known_sha256(self) -> None:
        self.assertEqual(digest_bytes(b""), hashlib.sha256(b"").hexdigest())
        self.assertEqual(digest_bytes(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_accepts_bytearray_and_memoryview(self) -> None:
        self.assertEqual(digest_bytes(bytearray(b"abc")), digest_bytes(b"abc"))
        self.assertEqual(digest_bytes(memoryview(b"abc")), digest_bytes(b"abc"))

    def test_rejects_str(self) -> None:
        with self.assertRaises(DigestIndexError):
            digest_bytes("abc")  # type: ignore[arg-type]

    def test_rejects_none_and_int(self) -> None:
        with self.assertRaises(DigestIndexError):
            digest_bytes(None)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            digest_bytes(3)  # type: ignore[arg-type]


class TestFileDigestValidation(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = fd("dir/sub/file.py", mode=0o755)
        self.assertEqual((record.path, record.size, record.mode), ("dir/sub/file.py", 5, 0o755))

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path=["a"])  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path="")

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path="/etc/passwd")

    def test_rejects_parent_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path="a/../b")

    def test_rejects_dot_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path="./a")

    def test_rejects_empty_segment(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path="a//b")

    def test_rejects_trailing_slash(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path="a/")

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path="a\\b")

    def test_rejects_newline_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path="a\nb")

    def test_rejects_nul_in_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(path="a\x00b")

    def test_rejects_uppercase_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(digest=H_A.upper())

    def test_rejects_short_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(digest=H_A[:-1])

    def test_rejects_non_hex_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(digest="z" * 64)

    def test_rejects_list_digest_without_type_error(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(digest=[H_A])  # type: ignore[arg-type]

    def test_rejects_bool_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(size=True)  # type: ignore[arg-type]

    def test_rejects_float_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(size=1.0)  # type: ignore[arg-type]

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(size=-1)

    def test_accepts_huge_size_without_overflow(self) -> None:
        # A very large int must be handled by comparison, never by float().
        big = 10**400
        record = fd(size=big)
        self.assertEqual(record.size, big)

    def test_rejects_mode_above_maximum(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(mode=0o10000)

    def test_rejects_negative_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(mode=-1)

    def test_rejects_huge_mode_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(mode=10**400)

    def test_rejects_bool_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            fd(mode=False)  # type: ignore[arg-type]

    def test_accepts_boundary_mode(self) -> None:
        self.assertEqual(fd(mode=0o7777).mode, 0o7777)
        self.assertEqual(fd(mode=0).mode, 0)

    def test_accepts_zero_size(self) -> None:
        self.assertEqual(fd(size=0).size, 0)


class TestDigestIndexModel(unittest.TestCase):
    def test_sorts_entries_by_path(self) -> None:
        index = DigestIndex([fd("b"), fd("a"), fd("a/z")])
        self.assertEqual(index.paths(), ("a", "a/z", "b"))

    def test_accepts_tuple_entries(self) -> None:
        index = DigestIndex((fd("x"),))
        self.assertEqual(len(index), 1)

    def test_empty_index_is_valid(self) -> None:
        index = DigestIndex([])
        self.assertEqual(len(index), 0)
        self.assertEqual(index.paths(), ())
        self.assertEqual(render_index(index), "")

    def test_rejects_set_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex({fd("a")})  # type: ignore[arg-type]

    def test_rejects_none_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(None)  # type: ignore[arg-type]

    def test_rejects_non_record_items(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([fd("a"), ("b", H_B, 1, 0o644)])  # type: ignore[list-item]

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([fd("a"), fd("a", digest=H_B)])

    def test_get_returns_record_or_none(self) -> None:
        index = DigestIndex([fd("a")])
        self.assertEqual(index.get("a"), fd("a"))
        self.assertIsNone(index.get("missing"))

    def test_get_validates_path(self) -> None:
        index = DigestIndex([fd("a")])
        with self.assertRaises(DigestIndexError):
            index.get("../a")
        with self.assertRaises(DigestIndexError):
            index.get(None)  # type: ignore[arg-type]

    def test_rename_pair_validates_paths(self) -> None:
        self.assertEqual(RenamePair("a", "b", H_A).new_path, "b")
        with self.assertRaises(DigestIndexError):
            RenamePair("a", "/b", H_A)
        with self.assertRaises(DigestIndexError):
            RenamePair("a", "b", "short")


class TestBuildIndexFromBytes(unittest.TestCase):
    def test_builds_sorted_index_with_default_mode(self) -> None:
        index = build_index_from_bytes({"b.txt": b"beta", "a.txt": b"alpha"})
        self.assertEqual(index.paths(), ("a.txt", "b.txt"))
        self.assertEqual(index.get("a.txt"), FileDigest("a.txt", H_A, 5, 0o644))

    def test_empty_mapping_gives_empty_index(self) -> None:
        self.assertEqual(len(build_index_from_bytes({})), 0)

    def test_empty_file_contents(self) -> None:
        index = build_index_from_bytes({"empty": b""})
        self.assertEqual(index.get("empty").size, 0)
        self.assertEqual(index.get("empty").digest, digest_bytes(b""))

    def test_modes_are_applied(self) -> None:
        index = build_index_from_bytes({"run.sh": b"#!"}, modes={"run.sh": 0o755})
        self.assertEqual(index.get("run.sh").mode, 0o755)

    def test_unknown_mode_path_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"a": b"x"}, modes={"typo": 0o755})

    def test_invalid_mode_value_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"a": b"x"}, modes={"a": 0o77777})

    def test_ignore_globs_drop_matching_paths(self) -> None:
        files = {"keep.py": b"1", "build/out.o": b"2", "cache.pyc": b"3", "pkg/mod.pyc": b"4"}
        index = build_index_from_bytes(files, ignore=["*.pyc", "build/*"])
        self.assertEqual(index.paths(), ("keep.py",))

    def test_basename_glob_matches_nested_file(self) -> None:
        index = build_index_from_bytes({"x/y/.DS_Store": b"", "x/y/z.txt": b"z"}, ignore=[".DS_Store"])
        self.assertEqual(index.paths(), ("x/y/z.txt",))

    def test_slash_glob_does_not_match_basename_only(self) -> None:
        index = build_index_from_bytes({"docs/a.md": b"a", "a.md": b"b"}, ignore=["docs/*.md"])
        self.assertEqual(index.paths(), ("a.md",))

    def test_ignore_accepts_tuple(self) -> None:
        index = build_index_from_bytes({"a.log": b"a", "b": b"b"}, ignore=("*.log",))
        self.assertEqual(index.paths(), ("b",))

    def test_ignore_none_means_nothing_ignored(self) -> None:
        self.assertEqual(len(build_index_from_bytes({"a": b"a"}, ignore=None)), 1)

    def test_ignore_rejects_plain_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"a": b"a"}, ignore="*.log")  # type: ignore[arg-type]

    def test_ignore_rejects_empty_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"a": b"a"}, ignore=[""])

    def test_ignore_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"a": b"a"}, ignore=[1])  # type: ignore[list-item]

    def test_ignore_rejects_set(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"a": b"a"}, ignore={"*.log"})  # type: ignore[arg-type]

    def test_rejects_non_mapping_files(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes([("a", b"a")])  # type: ignore[arg-type]

    def test_rejects_non_bytes_contents(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"a": "text"})  # type: ignore[dict-item]

    def test_rejects_invalid_path_key(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"../a": b"a"})

    def test_rejects_non_str_path_key_without_type_error(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({("a",): b"a"})  # type: ignore[dict-item]

    def test_rejects_modes_non_mapping(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"a": b"a"}, modes=[("a", 0o600)])  # type: ignore[arg-type]

    def test_rejects_bool_mode_value(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_bytes({"a": b"a"}, modes={"a": True})  # type: ignore[dict-item]


class TestBuildIndexFromDirectory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, data: bytes, mode: int | None = None) -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if mode is not None:
            os.chmod(target, mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(len(build_index_from_directory(self.root)), 0)

    def test_indexes_nested_files_with_digests(self) -> None:
        self._write("src/a.py", b"print(1)\n")
        self._write("README.md", b"hi")
        index = build_index_from_directory(str(self.root))
        self.assertEqual(index.paths(), ("README.md", "src/a.py"))
        self.assertEqual(index.get("src/a.py").digest, digest_bytes(b"print(1)\n"))
        self.assertEqual(index.get("src/a.py").size, 9)

    def test_accepts_pathlike_root(self) -> None:
        self._write("a", b"a")
        self.assertEqual(build_index_from_directory(self.root).paths(), ("a",))

    def test_mode_bits_are_recorded(self) -> None:
        self._write("run.sh", b"#!/bin/sh\n", mode=0o755)
        self.assertEqual(build_index_from_directory(self.root).get("run.sh").mode, 0o755)

    def test_ignore_prunes_directories_and_files(self) -> None:
        self._write("keep.txt", b"k")
        self._write("node_modules/pkg/index.js", b"x")
        self._write("debug.log", b"d")
        index = build_index_from_directory(self.root, ignore=["node_modules", "*.log"])
        self.assertEqual(index.paths(), ("keep.txt",))

    def test_symlinks_are_skipped(self) -> None:
        self._write("real.txt", b"r")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not supported")
        self.assertEqual(build_index_from_directory(self.root).paths(), ("real.txt",))

    def test_missing_root_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_directory(self.root / "missing")

    def test_file_root_is_rejected(self) -> None:
        self._write("f", b"f")
        with self.assertRaises(DigestIndexError):
            build_index_from_directory(self.root / "f")

    def test_empty_root_string_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_directory("")

    def test_nul_root_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_directory("a\x00b")

    def test_int_root_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_directory(5)  # type: ignore[arg-type]

    def test_ignore_validated_for_directories(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index_from_directory(self.root, ignore="*.log")  # type: ignore[arg-type]

    def test_large_file_hashed_in_chunks(self) -> None:
        data = b"x" * (CHUNK_SIZE * 2 + 7)
        self._write("big.bin", data)
        self.assertEqual(build_index_from_directory(self.root).get("big.bin").digest, digest_bytes(data))

    def test_output_is_deterministic(self) -> None:
        for name in ("c", "a/b", "a/a"):
            self._write(name, name.encode())
        first = render_index(build_index_from_directory(self.root))
        second = render_index(build_index_from_directory(self.root))
        self.assertEqual(first, second)


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes_are_clean(self) -> None:
        index = DigestIndex([fd("a"), fd("b", digest=H_B)])
        diff = diff_indexes(index, index)
        self.assertTrue(diff.is_clean)
        self.assertEqual(diff.unchanged, 2)

    def test_both_empty_is_clean(self) -> None:
        diff = diff_indexes(DigestIndex([]), DigestIndex([]))
        self.assertEqual(diff, IndexDiff((), (), (), (), (), 0))
        self.assertTrue(diff.is_clean)

    def test_added_and_removed(self) -> None:
        old = DigestIndex([fd("gone", digest=H_B)])
        new = DigestIndex([fd("new", digest=H_C)])
        diff = diff_indexes(old, new)
        self.assertEqual(tuple(x.path for x in diff.added), ("new",))
        self.assertEqual(tuple(x.path for x in diff.removed), ("gone",))
        self.assertFalse(diff.is_clean)

    def test_modified_content(self) -> None:
        old = DigestIndex([fd("a", digest=H_A)])
        new = DigestIndex([fd("a", digest=H_B)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.modified, (FilePair(fd("a", digest=H_A), fd("a", digest=H_B)),))
        self.assertEqual(diff.mode_changed, ())
        self.assertEqual(diff.renamed, ())

    def test_mode_change_only(self) -> None:
        old = DigestIndex([fd("run", mode=0o644)])
        new = DigestIndex([fd("run", mode=0o755)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, (FilePair(fd("run", mode=0o644), fd("run", mode=0o755)),))
        self.assertEqual(diff.modified, ())
        self.assertEqual(diff.unchanged, 0)

    def test_content_and_mode_change_is_modified_not_mode_changed(self) -> None:
        old = DigestIndex([fd("a", digest=H_A, mode=0o644)])
        new = DigestIndex([fd("a", digest=H_B, mode=0o600)])
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(diff.mode_changed, ())

    def test_rename_detected_by_digest(self) -> None:
        old = DigestIndex([fd("old/name.txt", digest=H_A)])
        new = DigestIndex([fd("new/name.txt", digest=H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.txt", "new/name.txt", H_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_disabled_reports_add_and_remove(self) -> None:
        old = DigestIndex([fd("x", digest=H_A)])
        new = DigestIndex([fd("y", digest=H_A)])
        diff = diff_indexes(old, new, detect_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(tuple(x.path for x in diff.removed), ("x",))
        self.assertEqual(tuple(x.path for x in diff.added), ("y",))

    def test_rename_pairs_are_sorted_one_to_one(self) -> None:
        old = DigestIndex([fd("b", digest=H_A), fd("a", digest=H_A)])
        new = DigestIndex([fd("z", digest=H_A), fd("y", digest=H_A), fd("x", digest=H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a", "x", H_A), RenamePair("b", "y", H_A)),
        )
        self.assertEqual(tuple(x.path for x in diff.added), ("z",))
        self.assertEqual(diff.removed, ())

    def test_rename_requires_matching_digest(self) -> None:
        old = DigestIndex([fd("a", digest=H_A)])
        new = DigestIndex([fd("b", digest=H_B)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(len(diff.removed), 1)

    def test_rename_with_same_path_not_treated_as_rename(self) -> None:
        old = DigestIndex([fd("a", digest=H_A)])
        new = DigestIndex([fd("a", digest=H_A), fd("b", digest=H_A)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(tuple(x.path for x in diff.added), ("b",))
        self.assertEqual(diff.unchanged, 1)

    def test_empty_to_populated(self) -> None:
        diff = diff_indexes(DigestIndex([]), DigestIndex([fd("a")]))
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(diff.removed, ())

    def test_populated_to_empty(self) -> None:
        diff = diff_indexes(DigestIndex([fd("a")]), DigestIndex([]))
        self.assertEqual(len(diff.removed), 1)
        self.assertEqual(diff.added, ())

    def test_diff_is_deterministic_across_input_order(self) -> None:
        old = DigestIndex([fd("c", digest=H_C), fd("a", digest=H_A)])
        new = DigestIndex([fd("b", digest=H_B), fd("a", digest=H_B)])
        self.assertEqual(diff_indexes(old, new), diff_indexes(DigestIndex([fd("a", digest=H_A), fd("c", digest=H_C)]), new))

    def test_rejects_non_index_old(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([fd("a")], DigestIndex([]))  # type: ignore[arg-type]

    def test_rejects_non_index_new(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex([]), None)  # type: ignore[arg-type]

    def test_rejects_non_bool_detect_renames(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex([]), DigestIndex([]), detect_renames=1)  # type: ignore[arg-type]

    def test_rejects_none_detect_renames(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex([]), DigestIndex([]), detect_renames=None)  # type: ignore[arg-type]


class TestRenderAndParse(unittest.TestCase):
    def test_render_format(self) -> None:
        index = DigestIndex([fd("b c.txt", digest=H_B, size=4, mode=0o755), fd("a", digest=H_A)])
        expected = f"{H_A}  0644  5  a\n{H_B}  0755  4  b c.txt\n"
        self.assertEqual(render_index(index), expected)

    def test_round_trip(self) -> None:
        index = DigestIndex([fd("a", digest=H_A, mode=0o600), fd("d/e", digest=H_C, size=0, mode=0o7777)])
        self.assertEqual(parse_index(render_index(index)), index)

    def test_parse_empty_text(self) -> None:
        self.assertEqual(len(parse_index("")), 0)

    def test_parse_rejects_missing_trailing_newline(self) -> None:
        line = f"{H_A}  0644  5  a"
        with self.assertRaises(DigestIndexError):
            parse_index(line)

    def test_parse_rejects_malformed_line_with_number(self) -> None:
        text = f"{H_A}  0644  5  a\nnot a record\n"
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(text)

    def test_parse_rejects_bad_digest(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "line 1"):
            parse_index(f"{H_A.upper()}  0644  5  a\n")

    def test_parse_rejects_leading_zero_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  05  a\n")

    def test_parse_rejects_unsafe_path(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "line 1"):
            parse_index(f"{H_A}  0644  5  ../a\n")

    def test_parse_rejects_five_digit_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  10644  5  a\n")

    def test_parse_rejects_blank_line(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(f"{H_A}  0644  5  a\n\n")

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"bytes")  # type: ignore[arg-type]

    def test_render_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            render_index({"a": fd("a")})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
