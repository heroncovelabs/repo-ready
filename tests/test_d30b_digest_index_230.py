import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_230 import (
    MODE_EXECUTABLE,
    MODE_REGULAR,
    DigestIndex,
    DigestIndexError,
    EntryChange,
    IndexDiff,
    IndexEntry,
    RenamedEntry,
    build_index,
    diff_indexes,
    is_ignored,
    parse_index,
    validate_ignore_globs,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = MODE_REGULAR) -> IndexEntry:
    return IndexEntry(path, sha(data), len(data), mode)


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"", mode: int = 0o644) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)
        return path


class IndexEntryTests(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        item = IndexEntry("src/a b.py", EMPTY_SHA, 0, MODE_EXECUTABLE)
        self.assertEqual(item.to_line(), f"{EMPTY_SHA} 755 0 src/a b.py")

    def test_default_mode_is_regular(self) -> None:
        self.assertEqual(IndexEntry("a", EMPTY_SHA, 0).mode, MODE_REGULAR)

    def test_rejects_bad_paths(self) -> None:
        bad = [
            "", "/abs", "a/", "a//b", "./a", "a/./b", "../a", "a/..", "a\\b",
            "a\nb", "a\x00b", "a\tb", "a\x7fb", "a\x85b", "bad\udcff", 5, None,
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, EMPTY_SHA, 0)  # type: ignore[arg-type]

    def test_rejects_bad_digests(self) -> None:
        for digest in ["", EMPTY_SHA.upper(), EMPTY_SHA[:-1], EMPTY_SHA + "0",
                       EMPTY_SHA + "\n", "g" * 64, 123]:
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, 0)  # type: ignore[arg-type]

    def test_rejects_bad_sizes(self) -> None:
        for size in [-1, 1.0, True, "1", None]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("a", EMPTY_SHA, size)  # type: ignore[arg-type]

    def test_accepts_size_boundaries(self) -> None:
        self.assertEqual(IndexEntry("a", EMPTY_SHA, 0).size, 0)
        self.assertEqual(IndexEntry("a", EMPTY_SHA, 2**63).size, 2**63)

    def test_rejects_bad_modes(self) -> None:
        for mode in [0o600, 0o777, 0o100644, 644, True, "644", None]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("a", EMPTY_SHA, 0, mode)  # type: ignore[arg-type]


class DigestIndexTests(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(index.to_canonical(), "")
        self.assertEqual(index.digest(), EMPTY_SHA)
        self.assertIsNone(index.get("a"))

    def test_from_entries_sorts_by_path(self) -> None:
        index = DigestIndex.from_entries([entry("b"), entry("a/z"), entry("a b")])
        self.assertEqual([e.path for e in index.entries], ["a b", "a/z", "b"])
        self.assertEqual(index.get("b"), entry("b"))

    def test_rejects_unsorted_duplicate_or_nested(self) -> None:
        cases = [
            (entry("b"), entry("a")),
            (entry("a"), entry("a", b"y")),
            (entry("a"), entry("a/b")),
        ]
        for entries in cases:
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex(entries)
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_entries([entry("a"), entry("a")])

    def test_rejects_non_tuple_and_foreign_items(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_entries(["a"])  # type: ignore[list-item]

    def test_canonical_round_trip_and_digest_stability(self) -> None:
        index = DigestIndex.from_entries(
            [entry("tool.sh", b"#!", MODE_EXECUTABLE), entry("data/empty", b"")]
        )
        text = index.to_canonical()
        self.assertEqual(
            text,
            f"{EMPTY_SHA} 644 0 data/empty\n{sha(b'#!')} 755 2 tool.sh\n",
        )
        self.assertEqual(parse_index(text), index)
        self.assertEqual(index.digest(), sha(text.encode("utf-8")))


class ParseIndexTests(unittest.TestCase):
    def test_empty_text_is_empty_index(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_rejects_malformed_records(self) -> None:
        line = f"{EMPTY_SHA} 644 0 a"
        bad = [
            line,  # missing trailing newline
            "\n",
            line + "\n\n",
            "\n" + line + "\n",
            f"{EMPTY_SHA}  644 0 a\n",
            f"{EMPTY_SHA} 644 00 a\n",
            f"{EMPTY_SHA} 644 01 a\n",
            f"{EMPTY_SHA} 644 -1 a\n",
            f"{EMPTY_SHA} 600 0 a\n",
            f"{EMPTY_SHA} 0644 0 a\n",
            f"{EMPTY_SHA.upper()} 644 0 a\n",
            f"{EMPTY_SHA} 644 0\n",
            f"{EMPTY_SHA} 644 0 a\r\n",
            f"{EMPTY_SHA} 644 0 /a\n",
            f"{EMPTY_SHA} 644 0 a/../b\n",
            f" {EMPTY_SHA} 644 0 a\n",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_path_keeps_spaces_verbatim(self) -> None:
        index = parse_index(f"{EMPTY_SHA} 644 0  a b \n")
        self.assertEqual(index.entries[0].path, " a b ")

    def test_rejects_non_canonical_order(self) -> None:
        for text in [
            f"{EMPTY_SHA} 644 0 b\n{EMPTY_SHA} 644 0 a\n",
            f"{EMPTY_SHA} 644 0 a\n{EMPTY_SHA} 644 0 a\n",
            f"{EMPTY_SHA} 644 0 a\n{EMPTY_SHA} 644 0 a/b\n",
        ]:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_error_names_line_number(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(f"{EMPTY_SHA} 644 0 a\nnope\n")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]


class IgnoreGlobTests(unittest.TestCase):
    def test_component_and_path_patterns(self) -> None:
        self.assertTrue(is_ignored("pkg/__pycache__/m.pyc", ["__pycache__"]))
        self.assertTrue(is_ignored("a/b.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build/out/x", ["build/*"]))
        self.assertFalse(is_ignored("src/build.py", ["build"]))
        self.assertFalse(is_ignored("src/build/x", ["build/*"]))
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))
        self.assertFalse(is_ignored("a", []))

    def test_validate_returns_tuple(self) -> None:
        self.assertEqual(validate_ignore_globs(["*.o", "dist"]), ("*.o", "dist"))
        self.assertEqual(validate_ignore_globs(()), ())

    def test_rejects_bad_globs(self) -> None:
        bad = ["*.pyc", b"*.pyc", None, [""], ["  "], [None], ["a\nb"], ["a\\b"],
               ["/abs"], ["dir/"], ["a//b"], ["a\x85"], {"*.o"}]
        for patterns in bad:
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                validate_ignore_globs(patterns)  # type: ignore[arg-type]

    def test_is_ignored_validates_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("../x", ["*"])


class BuildIndexTests(TreeTestCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_indexes_files_with_modes_and_digests(self) -> None:
        self.write("b.txt", b"hello")
        self.write("bin/run", b"#!/bin/sh\n", 0o750)
        self.write("a/empty", b"")
        index = build_index(str(self.root))
        self.assertEqual(
            index.entries,
            (
                IndexEntry("a/empty", EMPTY_SHA, 0, MODE_REGULAR),
                IndexEntry("b.txt", sha(b"hello"), 5, MODE_REGULAR),
                IndexEntry("bin/run", sha(b"#!/bin/sh\n"), 10, MODE_EXECUTABLE),
            ),
        )

    def test_build_is_deterministic(self) -> None:
        for name in ["z", "m/a", "m/b", "a"]:
            self.write(name, name.encode())
        first = build_index(self.root)
        self.assertEqual(first.to_canonical(), build_index(self.root).to_canonical())

    def test_ignore_globs_prune_files_and_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/__pycache__/m.pyc", b"c")
        self.write("dist/app.whl", b"w")
        index = build_index(self.root, ignore=["*.pyc", "__pycache__", "dist/*"])
        self.assertEqual([e.path for e in index.entries], ["keep.py"])

    def test_ignored_directory_is_not_descended(self) -> None:
        self.write("cache/f", b"x")
        os.symlink("/nonexistent", self.root / "cache" / "dangling")
        self.assertEqual(build_index(self.root, ignore=["cache"]), DigestIndex())

    def test_symlink_is_rejected_unless_ignored(self) -> None:
        self.write("real", b"x")
        os.symlink("real", self.root / "link")
        with self.assertRaisesRegex(DigestIndexError, "link"):
            build_index(self.root)
        self.assertEqual(
            [e.path for e in build_index(self.root, ignore=["link"]).entries], ["real"]
        )

    def test_rejects_invalid_roots_and_globs(self) -> None:
        file_path = self.write("f", b"x")
        for root in [file_path, self.root / "missing"]:
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)
        with self.assertRaises(DigestIndexError):
            build_index(123)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")

    def test_rejects_unrepresentable_file_names(self) -> None:
        self.write("bad\nname", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)


class DiffIndexesTests(unittest.TestCase):
    def test_identical_and_empty_indexes(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)
        index = DigestIndex.from_entries([entry("a"), entry("b", b"y")])
        self.assertEqual(diff_indexes(index, index), IndexDiff())

    def test_added_removed_modified_and_mode_changed(self) -> None:
        old = DigestIndex.from_entries(
            [entry("gone", b"g"), entry("edit", b"1"), entry("tool", b"t"),
             entry("both", b"b1")]
        )
        new = DigestIndex.from_entries(
            [entry("new", b"n"), entry("edit", b"2"),
             entry("tool", b"t", MODE_EXECUTABLE),
             entry("both", b"b2", MODE_EXECUTABLE)]
        )
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (entry("new", b"n"),))
        self.assertEqual(diff.removed, (entry("gone", b"g"),))
        self.assertEqual(
            diff.modified,
            (
                EntryChange(entry("both", b"b1"), entry("both", b"b2", MODE_EXECUTABLE)),
                EntryChange(entry("edit", b"1"), entry("edit", b"2")),
            ),
        )
        self.assertEqual(
            diff.mode_changed,
            (EntryChange(entry("tool", b"t"), entry("tool", b"t", MODE_EXECUTABLE)),),
        )
        self.assertEqual(diff.modified[0].path, "both")
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_rename_pairing(self) -> None:
        old = DigestIndex.from_entries([entry("old/a", b"same"), entry("x", b"x")])
        new = DigestIndex.from_entries(
            [entry("new/a", b"same", MODE_EXECUTABLE), entry("x", b"x")]
        )
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (RenamedEntry(entry("old/a", b"same"), entry("new/a", b"same", MODE_EXECUTABLE)),),
        )
        self.assertTrue(diff.renamed[0].mode_changed)
        self.assertEqual((diff.added, diff.removed), ((), ()))

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = DigestIndex.from_entries(
            [entry("r2", b"dup"), entry("r1", b"dup"), entry("r3", b"dup")]
        )
        new = DigestIndex.from_entries([entry("n2", b"dup"), entry("n1", b"dup")])
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(r.old.path, r.new.path) for r in diff.renamed], [("r1", "n1"), ("r2", "n2")]
        )
        self.assertFalse(diff.renamed[0].mode_changed)
        self.assertEqual(diff.removed, (entry("r3", b"dup"),))
        self.assertEqual(diff.added, ())

    def test_unmatched_content_is_not_paired(self) -> None:
        old = DigestIndex.from_entries([entry("a", b"1")])
        new = DigestIndex.from_entries([entry("b", b"2")])
        diff = diff_indexes(old, new)
        self.assertEqual((diff.added, diff.removed, diff.renamed),
                         ((entry("b", b"2"),), (entry("a", b"1"),), ()))

    def test_rejects_non_index_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), ())  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes("", DigestIndex())  # type: ignore[arg-type]

    def test_diff_of_built_trees(self) -> None:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            Path(a, "f.txt").write_bytes(b"content")
            Path(b, "g.txt").write_bytes(b"content")
            diff = diff_indexes(build_index(a), build_index(b))
        self.assertEqual([(r.old.path, r.new.path) for r in diff.renamed],
                         [("f.txt", "g.txt")])


if __name__ == "__main__":
    unittest.main()
