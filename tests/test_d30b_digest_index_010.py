import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_010 import (
    DigestIndex,
    DigestIndexError,
    FileEntry,
    IndexDiff,
    RenamePair,
    build_index,
    canonical_text,
    diff_indexes,
    index_digest,
    parse_canonical,
)

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, digest: str = HEX_A, size: int = 1, mode: int = 0o644) -> FileEntry:
    return FileEntry(path, digest, size, mode)


class TempTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"x", mode: int | None = None) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if mode is not None:
            os.chmod(path, mode)
        return path


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_fields(self) -> None:
        e = FileEntry("dir/file.txt", HEX_A, 10, 0o755)
        self.assertEqual((e.path, e.sha256, e.size, e.mode), ("dir/file.txt", HEX_A, 10, 0o755))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry("a").size = 2  # type: ignore[misc]

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry(b"a", HEX_A, 1, 0o644)  # type: ignore[arg-type]

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("", HEX_A, 1, 0o644)

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("/etc/passwd", HEX_A, 1, 0o644)

    def test_rejects_parent_component(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a/../b", HEX_A, 1, 0o644)

    def test_rejects_dot_and_empty_components(self) -> None:
        for bad in ("./a", "a/./b", "a//b", "a/"):
            with self.subTest(path=bad), self.assertRaises(DigestIndexError):
                FileEntry(bad, HEX_A, 1, 0o644)

    def test_rejects_backslash(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\\b", HEX_A, 1, 0o644)

    def test_rejects_nul_and_line_breaks_in_path(self) -> None:
        for bad in ("a\x00b", "a\nb", "a\rb"):
            with self.subTest(path=repr(bad)), self.assertRaises(DigestIndexError):
                FileEntry(bad, HEX_A, 1, 0o644)

    def test_rejects_non_utf8_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a\udcff", HEX_A, 1, 0o644)

    def test_rejects_uppercase_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", "A" * 64, 1, 0o644)

    def test_rejects_short_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", "a" * 63, 1, 0o644)

    def test_rejects_digest_with_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", HEX_A + "\n", 1, 0o644)

    def test_rejects_non_str_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", bytes(32), 1, 0o644)  # type: ignore[arg-type]

    def test_rejects_bool_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", HEX_A, True, 0o644)  # type: ignore[arg-type]

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", HEX_A, -1, 0o644)

    def test_rejects_float_size(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", HEX_A, 1.0, 0o644)  # type: ignore[arg-type]

    def test_rejects_huge_size_without_overflow(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", HEX_A, 10**400, 0o644)

    def test_rejects_mode_above_777(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", HEX_A, 1, 0o1000)

    def test_rejects_negative_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", HEX_A, 1, -1)

    def test_rejects_bool_mode(self) -> None:
        with self.assertRaises(DigestIndexError):
            FileEntry("a", HEX_A, 1, True)  # type: ignore[arg-type]

    def test_mode_boundaries_accepted(self) -> None:
        self.assertEqual(FileEntry("a", HEX_A, 0, 0).mode, 0)
        self.assertEqual(FileEntry("a", HEX_A, 0, 0o777).mode, 0o777)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(len(DigestIndex()), 0)
        self.assertEqual(DigestIndex().entries, ())

    def test_sorts_entries_by_path(self) -> None:
        index = DigestIndex([entry("z"), entry("a"), entry("m/b")])
        self.assertEqual([e.path for e in index.entries], ["a", "m/b", "z"])
        self.assertIsInstance(index.entries, tuple)

    def test_order_independent_equality(self) -> None:
        one = DigestIndex((entry("a"), entry("b")))
        two = DigestIndex((entry("b"), entry("a")))
        self.assertEqual(one, two)

    def test_duplicate_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", HEX_B)))

    def test_non_sequence_entries_rejected(self) -> None:
        for bad in (None, "a", {"a": 1}, 3, entry("a")):
            with self.subTest(value=repr(bad)), self.assertRaises(DigestIndexError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_non_entry_items_rejected(self) -> None:
        for bad in ([["a", HEX_A, 1, 0o644]], [None], ["a"]):
            with self.subTest(value=repr(bad)), self.assertRaises(DigestIndexError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_list_entries_accepted(self) -> None:
        self.assertEqual(len(DigestIndex([entry("a")])), 1)

    def test_by_path_mapping(self) -> None:
        index = DigestIndex((entry("a"), entry("b", HEX_B)))
        self.assertEqual(index.by_path()["b"].sha256, HEX_B)
        self.assertEqual(set(index.by_path()), {"a", "b"})


class TestBuildIndex(TempTree):
    def test_indexes_regular_files_with_digest_size_mode(self) -> None:
        self.write("a.txt", b"hello", mode=0o640)
        self.write("sub/b.bin", b"\x00\x01", mode=0o755)
        index = build_index(self.root)
        by = index.by_path()
        self.assertEqual(set(by), {"a.txt", "sub/b.bin"})
        self.assertEqual(by["a.txt"], FileEntry("a.txt", sha(b"hello"), 5, 0o640))
        self.assertEqual(by["sub/b.bin"], FileEntry("sub/b.bin", sha(b"\x00\x01"), 2, 0o755))

    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_empty_file_has_zero_size(self) -> None:
        self.write("empty", b"")
        self.assertEqual(build_index(self.root).entries[0].size, 0)
        self.assertEqual(build_index(self.root).entries[0].sha256, sha(b""))

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"q" * (3 * (1 << 16) + 5)
        self.write("big", data)
        entry_big = build_index(self.root).entries[0]
        self.assertEqual(entry_big.sha256, sha(data))
        self.assertEqual(entry_big.size, len(data))

    def test_accepts_path_like_and_str(self) -> None:
        self.write("f", b"1")
        self.assertEqual(build_index(str(self.root)), build_index(self.root))

    def test_ignore_exact_file(self) -> None:
        self.write("keep")
        self.write("drop.log")
        paths = [e.path for e in build_index(self.root, ["drop.log"]).entries]
        self.assertEqual(paths, ["keep"])

    def test_ignore_glob_matches_nested_files(self) -> None:
        self.write("a.pyc")
        self.write("pkg/b.pyc")
        self.write("pkg/c.py")
        paths = [e.path for e in build_index(self.root, ["*.pyc"]).entries]
        self.assertEqual(paths, ["pkg/c.py"])

    def test_ignore_directory_name_prunes_at_any_depth(self) -> None:
        self.write("__pycache__/x.pyc")
        self.write("pkg/__pycache__/y.pyc")
        self.write("pkg/z.py")
        paths = [e.path for e in build_index(self.root, ["__pycache__"]).entries]
        self.assertEqual(paths, ["pkg/z.py"])

    def test_ignore_glob_with_slash_matches_component_suffix(self) -> None:
        self.write("build/out.o")
        self.write("src/build/keep.txt")
        self.write("other.txt")
        paths = [e.path for e in build_index(self.root, ["build/*"]).entries]
        self.assertEqual(paths, ["other.txt"])

    def test_ignore_accepts_tuple_frozenset_and_set(self) -> None:
        self.write("a.log")
        self.write("b.txt")
        for container in (("*.log",), frozenset({"*.log"}), {"*.log"}):
            with self.subTest(container=type(container).__name__):
                paths = [e.path for e in build_index(self.root, container).entries]
                self.assertEqual(paths, ["b.txt"])

    def test_ignore_rejects_bare_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, "*.log")  # type: ignore[arg-type]

    def test_ignore_rejects_none(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, None)  # type: ignore[arg-type]

    def test_ignore_rejects_non_str_pattern(self) -> None:
        for bad in ([1], [b"*.log"], [None]):
            with self.subTest(value=repr(bad)), self.assertRaises(DigestIndexError):
                build_index(self.root, bad)  # type: ignore[arg-type]

    def test_ignore_rejects_empty_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, [""])

    def test_ignore_rejects_absolute_pattern(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ["/tmp/*"])

    def test_ignore_rejects_nul_or_newline_pattern(self) -> None:
        for bad in ("a\x00", "a\nb"):
            with self.subTest(pattern=repr(bad)), self.assertRaises(DigestIndexError):
                build_index(self.root, [bad])

    def test_missing_root_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_as_root_rejected(self) -> None:
        f = self.write("f")
        with self.assertRaises(DigestIndexError):
            build_index(f)

    def test_root_wrong_type_rejected(self) -> None:
        for bad in (None, 3, b"/tmp", True, ["/tmp"]):
            with self.subTest(value=repr(bad)), self.assertRaises(DigestIndexError):
                build_index(bad)  # type: ignore[arg-type]

    def test_root_empty_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index("")

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_rejected_not_followed(self) -> None:
        target = self.write("target.txt")
        os.symlink(target, self.root / "link.txt")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_ignored_symlink_is_not_an_error(self) -> None:
        target = self.write("target.txt")
        os.symlink(target, self.root / "link.txt")
        paths = [e.path for e in build_index(self.root, ["link.txt"]).entries]
        self.assertEqual(paths, ["target.txt"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unsupported")
    def test_special_file_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_build_is_deterministic(self) -> None:
        for name in ("z", "a/b", "a/a", "m"):
            self.write(name, name.encode())
        self.assertEqual(index_digest(build_index(self.root)), index_digest(build_index(self.root)))


class TestCanonicalText(unittest.TestCase):
    def test_empty_index_renders_empty_text(self) -> None:
        self.assertEqual(canonical_text(DigestIndex()), "")

    def test_format_line(self) -> None:
        index = DigestIndex((FileEntry("a b.txt", HEX_A, 12, 0o755),))
        self.assertEqual(canonical_text(index), f"{HEX_A} 0755 12 a b.txt\n")

    def test_sorted_by_path(self) -> None:
        index = DigestIndex((entry("b"), entry("a")))
        self.assertEqual(
            canonical_text(index),
            f"{HEX_A} 0644 1 a\n{HEX_A} 0644 1 b\n",
        )

    def test_rejects_non_index(self) -> None:
        for bad in (None, (), [entry("a")], "text"):
            with self.subTest(value=repr(bad)), self.assertRaises(DigestIndexError):
                canonical_text(bad)  # type: ignore[arg-type]

    def test_round_trip(self) -> None:
        index = DigestIndex((entry("x/y z", HEX_C, 9, 0o600), entry("a", HEX_B, 0, 0)))
        self.assertEqual(parse_canonical(canonical_text(index)), index)


class TestIndexDigest(unittest.TestCase):
    def test_digest_is_sha256_of_canonical_text(self) -> None:
        index = DigestIndex((entry("a"),))
        expected = hashlib.sha256(canonical_text(index).encode()).hexdigest()
        self.assertEqual(index_digest(index), expected)

    def test_empty_index_digest(self) -> None:
        self.assertEqual(index_digest(DigestIndex()), sha(b""))

    def test_digest_changes_with_mode(self) -> None:
        self.assertNotEqual(
            index_digest(DigestIndex((entry("a", mode=0o644),))),
            index_digest(DigestIndex((entry("a", mode=0o755),))),
        )

    def test_digest_independent_of_input_order(self) -> None:
        self.assertEqual(
            index_digest(DigestIndex((entry("a"), entry("b", HEX_B)))),
            index_digest(DigestIndex((entry("b", HEX_B), entry("a")))),
        )

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            index_digest("nope")  # type: ignore[arg-type]


class TestParseCanonical(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(parse_canonical(""), DigestIndex())

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"", 0, ["x"]):
            with self.subTest(value=repr(bad)), self.assertRaises(DigestIndexError):
                parse_canonical(bad)  # type: ignore[arg-type]

    def test_requires_trailing_newline(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical(f"{HEX_A} 0644 1 a")

    def test_rejects_too_few_fields(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical(f"{HEX_A} 0644 1\n")

    def test_rejects_newline_only_record(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical("\n")

    def test_rejects_bad_mode_text(self) -> None:
        for bad in ("644", "0999", "00644", "0o644"):
            with self.subTest(mode=bad), self.assertRaises(DigestIndexError):
                parse_canonical(f"{HEX_A} {bad} 1 a\n")

    def test_rejects_bad_size_text(self) -> None:
        for bad in ("-1", "01", "1.5", "x", ""):
            with self.subTest(size=bad), self.assertRaises(DigestIndexError):
                parse_canonical(f"{HEX_A} 0644 {bad} a\n")

    def test_rejects_bad_digest(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical("zz 0644 1 a\n")

    def test_rejects_duplicate_paths(self) -> None:
        text = f"{HEX_A} 0644 1 a\n{HEX_B} 0644 1 a\n"
        with self.assertRaises(DigestIndexError):
            parse_canonical(text)

    def test_rejects_unsafe_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_canonical(f"{HEX_A} 0644 1 ../a\n")


class TestDiffIndexes(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        index = DigestIndex((entry("a"), entry("b", HEX_B)))
        diff = diff_indexes(index, index)
        self.assertTrue(diff.identical)
        self.assertEqual(diff.unchanged, ("a", "b"))
        self.assertEqual(diff.renamed, ())

    def test_empty_indexes(self) -> None:
        diff = diff_indexes(DigestIndex(), DigestIndex())
        self.assertEqual(diff, IndexDiff())
        self.assertTrue(diff.identical)

    def test_added_and_removed(self) -> None:
        old = DigestIndex((entry("gone", HEX_A),))
        new = DigestIndex((entry("new", HEX_B),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_content_modified(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a", HEX_A),)), DigestIndex((entry("a", HEX_B),)))
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ())

    def test_size_only_change_is_modified(self) -> None:
        diff = diff_indexes(DigestIndex((entry("a", size=1),)), DigestIndex((entry("a", size=2),)))
        self.assertEqual(diff.modified, ("a",))

    def test_mode_changed(self) -> None:
        diff = diff_indexes(
            DigestIndex((entry("run.sh", mode=0o644),)),
            DigestIndex((entry("run.sh", mode=0o755),)),
        )
        self.assertEqual(diff.mode_changed, ("run.sh",))
        self.assertEqual(diff.modified, ())
        self.assertFalse(diff.identical)

    def test_mode_and_content_both_reported(self) -> None:
        diff = diff_indexes(
            DigestIndex((entry("a", HEX_A, mode=0o644),)),
            DigestIndex((entry("a", HEX_B, mode=0o600),)),
        )
        self.assertEqual(diff.modified, ("a",))
        self.assertEqual(diff.mode_changed, ("a",))

    def test_rename_detected_by_digest_and_mode(self) -> None:
        old = DigestIndex((entry("old/name.txt", HEX_A),))
        new = DigestIndex((entry("new/name.txt", HEX_A),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.txt", "new/name.txt", HEX_A),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff.removed, ())

    def test_rename_requires_same_mode(self) -> None:
        old = DigestIndex((entry("a", HEX_A, mode=0o644),))
        new = DigestIndex((entry("b", HEX_A, mode=0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, ("b",))
        self.assertEqual(diff.removed, ("a",))

    def test_rename_pairing_is_deterministic_in_sorted_order(self) -> None:
        old = DigestIndex((entry("z_old", HEX_A), entry("a_old", HEX_A)))
        new = DigestIndex((entry("m_new", HEX_A), entry("b_new", HEX_A)))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamePair("a_old", "b_new", HEX_A), RenamePair("z_old", "m_new", HEX_A)),
        )

    def test_unpaired_duplicate_digest_stays_added_or_removed(self) -> None:
        old = DigestIndex((entry("a", HEX_A),))
        new = DigestIndex((entry("b", HEX_A), entry("c", HEX_A)))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "b", HEX_A),))
        self.assertEqual(diff.added, ("c",))
        self.assertEqual(diff.removed, ())

    def test_rename_does_not_hide_modification_of_other_path(self) -> None:
        old = DigestIndex((entry("a", HEX_A), entry("keep", HEX_B)))
        new = DigestIndex((entry("b", HEX_A), entry("keep", HEX_C)))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a", "b", HEX_A),))
        self.assertEqual(diff.modified, ("keep",))

    def test_diff_is_deterministic(self) -> None:
        old = DigestIndex((entry("x", HEX_A), entry("y", HEX_B)))
        new = DigestIndex((entry("w", HEX_A), entry("y", HEX_C)))
        self.assertEqual(diff_indexes(old, new), diff_indexes(old, new))

    def test_results_are_sorted(self) -> None:
        old = DigestIndex((entry("q", HEX_A), entry("p", HEX_B)))
        new = DigestIndex((entry("t", HEX_C), entry("s", HEX_A)))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("t",))
        self.assertEqual(diff.removed, ("p",))
        self.assertEqual(diff.renamed, (RenamePair("q", "s", HEX_A),))

    def test_rejects_non_index_arguments(self) -> None:
        good = DigestIndex()
        for bad in (None, [], "x", {}):
            with self.subTest(value=repr(bad)):
                with self.assertRaises(DigestIndexError):
                    diff_indexes(bad, good)  # type: ignore[arg-type]
                with self.assertRaises(DigestIndexError):
                    diff_indexes(good, bad)  # type: ignore[arg-type]


class TestTreeDiffEndToEnd(TempTree):
    def test_end_to_end_tree_diff(self) -> None:
        old_root = self.root / "old"
        new_root = self.root / "new"
        old_files = (
            ("a.txt", b"same", None),
            ("moved.txt", b"payload", None),
            ("changed.txt", b"v1", None),
            ("chmod.sh", b"#!/bin/sh\n", 0o644),
            ("ignored.log", b"noise", None),
        )
        new_files = (
            ("a.txt", b"same", None),
            ("relocated/moved.txt", b"payload", None),
            ("changed.txt", b"v2", None),
            ("chmod.sh", b"#!/bin/sh\n", 0o755),
            ("ignored.log", b"other noise", None),
            ("extra.txt", b"new", None),
        )
        for root, files in ((old_root, old_files), (new_root, new_files)):
            for rel, data, mode in files:
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                if mode is not None:
                    os.chmod(path, mode)

        diff = diff_indexes(build_index(old_root, ["*.log"]), build_index(new_root, ["*.log"]))
        self.assertEqual(
            diff.renamed, (RenamePair("moved.txt", "relocated/moved.txt", sha(b"payload")),)
        )
        self.assertEqual(diff.added, ("extra.txt",))
        self.assertEqual(diff.removed, ())
        self.assertEqual(diff.modified, ("changed.txt",))
        self.assertEqual(diff.mode_changed, ("chmod.sh",))
        self.assertEqual(diff.unchanged, ("a.txt",))


if __name__ == "__main__":
    unittest.main()
