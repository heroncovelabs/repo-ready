import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_250 import (
    DigestIndex,
    DigestIndexError,
    EntryChange,
    FileEntry,
    Rename,
    build_index,
    diff_indexes,
    is_ignored,
    parse_index,
    validate_path,
    validate_pattern,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> FileEntry:
    return FileEntry(path=path, sha256=sha(data), size=len(data), mode=mode)


class FileEntryTests(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        item = entry("src/a b.py", b"hello", 0o755)
        self.assertEqual(item.to_line(), f"{sha(b'hello')} 0755 5 src/a b.py")

    def test_boundary_values_accepted(self) -> None:
        FileEntry("a", "0" * 64, 0, 0)
        FileEntry("a", "f" * 64, 2**40, 0o7777)

    def test_invalid_paths_rejected(self) -> None:
        bad = ["", "/abs", "a//b", "a/", "./a", "a/./b", "a/../b", "..", "a\\b",
               "a\nb", "a\n", "a\x00b", "a\tb", "a\x85b", "a\udcffb", None, 3]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                validate_path(path)  # type: ignore[arg-type]

    def test_invalid_digest_rejected(self) -> None:
        for digest in ["", "0" * 63, "0" * 65, "A" * 64, "g" * 64, "0" * 64 + "\n", None]:
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                FileEntry("a", digest, 0, 0o644)  # type: ignore[arg-type]

    def test_invalid_size_rejected(self) -> None:
        for size in [-1, 1.0, True, "1", None]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                FileEntry("a", "0" * 64, size, 0o644)  # type: ignore[arg-type]

    def test_invalid_mode_rejected(self) -> None:
        for mode in [-1, 0o10000, False, 0o644 * 1.0, "644", None]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                FileEntry("a", "0" * 64, 0, mode)  # type: ignore[arg-type]


class DigestIndexTests(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(len(index), 0)
        self.assertEqual(index.to_text(), "")
        self.assertEqual(index.digest(), sha(b""))
        self.assertEqual(parse_index(""), index)

    def test_entries_sorted_and_lookup(self) -> None:
        index = DigestIndex((entry("b"), entry("a/z"), entry("a")))
        self.assertEqual(index.paths(), ("a", "a/z", "b"))
        self.assertIn("a/z", index)
        self.assertNotIn("c", index)
        self.assertEqual(index.get("b"), entry("b"))
        self.assertIsNone(index.get("c"))

    def test_order_independent_equality_and_digest(self) -> None:
        one = DigestIndex((entry("a"), entry("b", b"y")))
        two = DigestIndex([entry("b", b"y"), entry("a")])
        self.assertEqual(one, two)
        self.assertEqual(one.digest(), two.digest())

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("a"), entry("a", b"other")))

    def test_bad_entries_rejected(self) -> None:
        for entries in ["a", b"a", 5, ("a",), (None,)]:
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex(entries)  # type: ignore[arg-type]

    def test_text_round_trip(self) -> None:
        index = DigestIndex((entry("x y/z", b"1", 0o600), entry("a", b"", 0o4755)))
        text = index.to_text()
        self.assertEqual(
            text,
            f"{sha(b'')} 4755 0 a\n{sha(b'1')} 0600 1 x y/z\n",
        )
        self.assertEqual(parse_index(text), index)

    def test_parse_sorts_unordered_lines(self) -> None:
        text = entry("b").to_line() + "\n" + entry("a").to_line() + "\n"
        self.assertEqual(parse_index(text).paths(), ("a", "b"))


class ParseIndexErrorTests(unittest.TestCase):
    def test_malformed_records_rejected(self) -> None:
        good = entry("a").to_line()
        digest = sha(b"x")
        bad = [
            good,  # missing trailing newline
            good + "\n\n",  # blank line
            "\n",
            good + "\r\n",
            f"{digest} 644 1 a\n",  # mode needs four digits
            f"{digest} 0844 1 a\n",  # non-octal mode
            f"{digest} 00644 1 a\n",
            f"{digest} 0644 01 a\n",  # leading zero size
            f"{digest} 0644 -1 a\n",
            f"{digest} 0644 1 \n",  # empty path
            f"{digest}  0644 1 a\n",
            f"{digest.upper()} 0644 1 a\n",
            f"{digest} 0644 1 /a\n",
            f"{digest} 0644 1 a/../b\n",
            good + "\n" + good + "\n",  # duplicate path
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]

    def test_error_reports_line_number(self) -> None:
        text = entry("a").to_line() + "\nnot a record\n"
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(text)


class IgnoreTests(unittest.TestCase):
    def test_single_segment_pattern_matches_any_depth(self) -> None:
        self.assertTrue(is_ignored("a/b/x.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("pkg/__pycache__/m.py", ["__pycache__"]))
        self.assertFalse(is_ignored("a/b/x.py", ["*.pyc"]))

    def test_multi_segment_pattern_anchored_at_root(self) -> None:
        self.assertTrue(is_ignored("build/out.log", ["build/*.log"]))
        self.assertFalse(is_ignored("src/build/out.log", ["build/*.log"]))
        self.assertFalse(is_ignored("build/sub/out.log", ["build/*.log"]))

    def test_directory_pattern_covers_subtree(self) -> None:
        self.assertTrue(is_ignored("docs/api/index.html", ["docs/api"]))
        self.assertFalse(is_ignored("docs/apis/index.html", ["docs/api"]))

    def test_recursive_segment(self) -> None:
        self.assertTrue(is_ignored("a/b/c/tmp/x", ["**/tmp"]))
        self.assertTrue(is_ignored("tmp/x", ["**/tmp"]))
        self.assertTrue(is_ignored("a/b/c.txt", ["a/**/*.txt"]))
        self.assertTrue(is_ignored("a/c.txt", ["a/**/*.txt"]))
        self.assertTrue(is_ignored("anything/at/all", ["**"]))

    def test_no_patterns(self) -> None:
        self.assertFalse(is_ignored("a", []))

    def test_invalid_patterns_rejected(self) -> None:
        for pattern in ["", "/a", "a/", "a//b", "../a", "a/./b", "a\\b", "a\n", None]:
            with self.subTest(pattern=pattern), self.assertRaises(DigestIndexError):
                validate_pattern(pattern)  # type: ignore[arg-type]
            with self.subTest(pattern=pattern), self.assertRaises(DigestIndexError):
                is_ignored("a", [pattern])  # type: ignore[list-item]

    def test_string_patterns_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("a", "a")


class BuildIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_indexes_files_with_digest_size_mode(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        index = build_index(self.root)
        self.assertEqual(index.paths(), ("a/empty", "a/run.sh", "b.txt"))
        self.assertEqual(index.get("a/run.sh"), FileEntry("a/run.sh", sha(b"#!/bin/sh\n"), 10, 0o755))
        self.assertEqual(index.get("a/empty"), FileEntry("a/empty", sha(b""), 0, 0o644))

    def test_large_file_hashed_in_chunks(self) -> None:
        data = os.urandom(200_000)
        self.write("big.bin", data)
        self.assertEqual(build_index(self.root).get("big.bin").sha256, sha(data))

    def test_ignore_globs_applied(self) -> None:
        self.write("keep.py", b"1")
        self.write("skip.pyc", b"2")
        self.write("pkg/__pycache__/m.pyc", b"3")
        self.write("build/out/x", b"4")
        self.write("src/build/y", b"5")
        index = build_index(self.root, ignore=["*.pyc", "__pycache__", "build/out"])
        self.assertEqual(index.paths(), ("keep.py", "src/build/y"))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_skipped(self) -> None:
        self.write("real", b"data")
        (self.root / "link").symlink_to(self.root / "real")
        self.assertEqual(build_index(self.root).paths(), ("real",))

    def test_build_is_deterministic(self) -> None:
        for name in ["z", "m/n", "a", "m/a"]:
            self.write(name, name.encode())
        first = build_index(self.root)
        self.assertEqual(first.to_text(), build_index(self.root).to_text())
        self.assertEqual(parse_index(first.to_text()), first)

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        self.write("file", b"")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["/abs"])


class DiffIndexesTests(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)
        index = DigestIndex((entry("a"),))
        self.assertTrue(diff_indexes(index, index).is_empty)

    def test_added_removed_modified(self) -> None:
        old = DigestIndex((entry("keep"), entry("gone", b"g"), entry("edit", b"1")))
        new = DigestIndex((entry("keep"), entry("new", b"n"), entry("edit", b"2")))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (entry("new", b"n"),))
        self.assertEqual(diff.removed, (entry("gone", b"g"),))
        self.assertEqual(diff.modified, (EntryChange(entry("edit", b"1"), entry("edit", b"2")),))
        self.assertEqual(diff.modified[0].path, "edit")
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_mode_change_detection_toggle(self) -> None:
        old = DigestIndex((entry("s", mode=0o644),))
        new = DigestIndex((entry("s", mode=0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, (EntryChange(old.entries[0], new.entries[0]),))
        self.assertEqual(diff.modified, ())
        self.assertTrue(diff_indexes(old, new, check_mode=False).is_empty)

    def test_content_and_mode_change_reported_as_modified(self) -> None:
        old = DigestIndex((entry("s", b"1", 0o644),))
        new = DigestIndex((entry("s", b"2", 0o755),))
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(diff.mode_changed, ())

    def test_rename_pairing(self) -> None:
        old = DigestIndex((entry("old/a", b"A"), entry("old/b", b"B", 0o644)))
        new = DigestIndex((entry("new/a", b"A"), entry("new/b", b"B", 0o755)))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (
                Rename(entry("old/a", b"A"), entry("new/a", b"A")),
                Rename(entry("old/b", b"B"), entry("new/b", b"B", 0o755)),
            ),
        )
        self.assertFalse(diff.renamed[0].mode_changed)
        self.assertTrue(diff.renamed[1].mode_changed)
        self.assertEqual((diff.added, diff.removed), ((), ()))

    def test_rename_pairing_disabled(self) -> None:
        old = DigestIndex((entry("a", b"A"),))
        new = DigestIndex((entry("b", b"A"),))
        diff = diff_indexes(old, new, pair_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, (entry("b", b"A"),))
        self.assertEqual(diff.removed, (entry("a", b"A"),))

    def test_duplicate_content_pairs_deterministically(self) -> None:
        old = DigestIndex((entry("r2", b"same"), entry("r1", b"same"), entry("r3", b"same")))
        new = DigestIndex((entry("n2", b"same"), entry("n1", b"same")))
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(r.old.path, r.new.path) for r in diff.renamed],
            [("r1", "n1"), ("r2", "n2")],
        )
        self.assertEqual(diff.removed, (entry("r3", b"same"),))
        self.assertEqual(diff.added, ())

    def test_unmatched_removed_stay_sorted(self) -> None:
        old = DigestIndex((entry("b", b"B"), entry("a", b"A"), entry("c", b"A")))
        new = DigestIndex((entry("d", b"A"),))
        diff = diff_indexes(old, new)
        self.assertEqual([e.path for e in diff.removed], ["b", "c"])

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), "")  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
