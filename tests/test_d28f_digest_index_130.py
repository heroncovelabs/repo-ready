import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_130 import (
    DigestIndex,
    DigestIndexError,
    EntryChange,
    IndexEntry,
    RenamePair,
    build_index,
    diff_indexes,
    is_ignored,
    parse_index,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha(data), len(data), mode)


class IndexEntryTest(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        item = entry("dir/file name.txt", b"abc", 0o755)
        self.assertEqual(item.to_line(), f"{sha(b'abc')} 0755 3 dir/file name.txt")

    def test_boundary_values_accepted(self) -> None:
        IndexEntry("a", "0" * 64, 0, 0)
        IndexEntry("a", "f" * 64, 2**40, 0o7777)

    def test_invalid_paths_rejected(self) -> None:
        for path in ["", "/abs", "a//b", "./a", "a/../b", "a/", "a\\b", "a\nb", "a\0b", 3]:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, "0" * 64, 0)

    def test_invalid_digest_rejected(self) -> None:
        for digest in ["0" * 63, "0" * 65, "A" * 64, "g" * 64, None]:
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, 0)

    def test_invalid_size_and_mode_rejected(self) -> None:
        for size in [-1, True, 1.0, "1"]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("a", "0" * 64, size)
        for mode in [-1, 0o10000, False, "644"]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("a", "0" * 64, 0, mode)


class DigestIndexTest(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(len(index), 0)
        self.assertEqual(index.to_text(), "")
        self.assertEqual(index.digest(), sha(b""))
        self.assertEqual(parse_index(""), index)

    def test_entries_sorted_and_lookup(self) -> None:
        index = DigestIndex((entry("b"), entry("a/z"), entry("a")))
        self.assertEqual(index.paths(), ("a", "a/z", "b"))
        self.assertEqual(index.get("a/z"), entry("a/z"))
        self.assertIsNone(index.get("missing"))

    def test_order_independent_digest(self) -> None:
        first = DigestIndex((entry("a", b"1"), entry("b", b"2")))
        second = DigestIndex((entry("b", b"2"), entry("a", b"1")))
        self.assertEqual(first, second)
        self.assertEqual(first.digest(), second.digest())

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a", b"1"), entry("a", b"2")))

    def test_non_entries_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]


class ParseIndexTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        index = DigestIndex((entry("x y/z", b"q", 0o600), entry("a", b"", 0o755)))
        self.assertEqual(parse_index(index.to_text()), index)

    def test_blank_lines_ignored(self) -> None:
        text = "\n" + entry("a").to_line() + "\n\n"
        self.assertEqual(parse_index(text).paths(), ("a",))

    def test_malformed_records_rejected(self) -> None:
        digest = "0" * 64
        bad_lines = [
            f"{digest} 0644 1",
            f"{digest} 644 1 a",
            f"{digest} 0648 1 a",
            f"{digest} 0644 -1 a",
            f"{digest} 0644 1x a",
            f"{digest} 0644 1 /a",
            f"{'Z' * 64} 0644 1 a",
        ]
        for line in bad_lines:
            with self.subTest(line=line), self.assertRaisesRegex(DigestIndexError, "line 1"):
                parse_index(line)

    def test_duplicate_records_rejected(self) -> None:
        line = entry("a").to_line()
        with self.assertRaisesRegex(DigestIndexError, "duplicate"):
            parse_index(f"{line}\n{line}\n")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"data")  # type: ignore[arg-type]


class IgnoreTest(unittest.TestCase):
    def test_segment_and_path_patterns(self) -> None:
        self.assertTrue(is_ignored("pkg/mod.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build/out/bin", ["build"]))
        self.assertTrue(is_ignored("docs/api/x.md", ["docs/*/x.md"]))
        self.assertFalse(is_ignored("src/docs/api/x.md", ["docs/*/x.md"]))
        self.assertFalse(is_ignored("a.py", ["*.pyc"]))
        self.assertFalse(is_ignored("a.py", []))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))

    def test_invalid_patterns_rejected(self) -> None:
        for patterns in ["*.pyc", [""], ["/"], [None]]:
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                is_ignored("a", patterns)  # type: ignore[arg-type]


class BuildIndexTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relative: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_records_digest_size_and_mode(self) -> None:
        self.write("b.txt", b"hello")
        self.write("sub/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("sub/empty", b"")
        index = build_index(self.root)
        self.assertEqual(index.paths(), ("b.txt", "sub/empty", "sub/run.sh"))
        self.assertEqual(index.get("b.txt"), IndexEntry("b.txt", sha(b"hello"), 5, 0o644))
        self.assertEqual(index.get("sub/run.sh").mode, 0o755)
        self.assertEqual(index.get("sub/empty").sha256, sha(b""))

    def test_large_file_hashed_in_chunks(self) -> None:
        data = os.urandom(200_000)
        self.write("big.bin", data)
        self.assertEqual(build_index(self.root).get("big.bin").sha256, sha(data))

    def test_ignore_globs_prune_files_and_directories(self) -> None:
        self.write("keep.py", b"1")
        self.write("drop.pyc", b"2")
        self.write("build/out.bin", b"3")
        self.write("docs/gen/api.md", b"4")
        self.write("docs/guide.md", b"5")
        index = build_index(self.root, ignore=["*.pyc", "build", "docs/gen"])
        self.assertEqual(index.paths(), ("docs/guide.md", "keep.py"))

    def test_symlinks_skipped(self) -> None:
        self.write("real.txt", b"data")
        self.write("dir/inner.txt", b"inner")
        (self.root / "link.txt").symlink_to(self.root / "real.txt")
        (self.root / "dirlink").symlink_to(self.root / "dir", target_is_directory=True)
        self.assertEqual(build_index(self.root).paths(), ("dir/inner.txt", "real.txt"))

    def test_deterministic_across_builds(self) -> None:
        for name in ["c", "a", "b/z", "b/a"]:
            self.write(name, name.encode())
        self.assertEqual(build_index(self.root).to_text(), build_index(self.root).to_text())

    def test_invalid_root_rejected(self) -> None:
        self.write("file", b"")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_invalid_ignore_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")


class DiffIndexesTest(unittest.TestCase):
    def test_identical_and_empty_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)
        index = DigestIndex((entry("a"),))
        self.assertTrue(diff_indexes(index, index).is_clean)

    def test_added_removed_modified(self) -> None:
        old = DigestIndex((entry("keep", b"k"), entry("gone", b"g"), entry("edit", b"1")))
        new = DigestIndex((entry("keep", b"k"), entry("new", b"n"), entry("edit", b"2")))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (entry("new", b"n"),))
        self.assertEqual(diff.removed, (entry("gone", b"g"),))
        self.assertEqual(diff.modified, (EntryChange(entry("edit", b"1"), entry("edit", b"2")),))
        self.assertEqual(diff.modified[0].path, "edit")
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_clean)

    def test_mode_change_reported_unless_disabled(self) -> None:
        old = DigestIndex((entry("run.sh", b"s", 0o644),))
        new = DigestIndex((entry("run.sh", b"s", 0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, (EntryChange(old.entries[0], new.entries[0]),))
        self.assertEqual(diff.modified, ())
        self.assertTrue(diff_indexes(old, new, check_mode=False).is_clean)

    def test_content_and_mode_change_is_modified(self) -> None:
        old = DigestIndex((entry("f", b"1", 0o644),))
        new = DigestIndex((entry("f", b"2", 0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(diff.mode_changed, ())

    def test_rename_pairing(self) -> None:
        old = DigestIndex((entry("old/a.txt", b"same", 0o644),))
        new = DigestIndex((entry("new/a.txt", b"same", 0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair(old.entries[0], new.entries[0]),))
        self.assertTrue(diff.renamed[0].mode_changed)
        self.assertEqual((diff.added, diff.removed), ((), ()))

    def test_duplicate_content_paired_in_sorted_order(self) -> None:
        old = DigestIndex((entry("b1", b"dup"), entry("a1", b"dup"), entry("c1", b"dup")))
        new = DigestIndex((entry("z2", b"dup"), entry("y2", b"dup")))
        diff = diff_indexes(old, new)
        pairs = [(pair.old.path, pair.new.path) for pair in diff.renamed]
        self.assertEqual(pairs, [("a1", "y2"), ("b1", "z2")])
        self.assertEqual(diff.removed, (entry("c1", b"dup"),))
        self.assertEqual(diff.added, ())

    def test_same_digest_different_size_not_renamed(self) -> None:
        digest = sha(b"x")
        old = DigestIndex((IndexEntry("a", digest, 1),))
        new = DigestIndex((IndexEntry("b", digest, 2),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(len(diff.removed), 1)

    def test_diff_of_built_trees(self) -> None:
        with tempfile.TemporaryDirectory() as before, tempfile.TemporaryDirectory() as after:
            Path(before, "a.txt").write_bytes(b"move me")
            Path(after, "b.txt").write_bytes(b"move me")
            diff = diff_indexes(build_index(before), build_index(after))
        self.assertEqual([(p.old.path, p.new.path) for p in diff.renamed], [("a.txt", "b.txt")])

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), [])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
