import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_090 import (
    DigestIndex,
    DigestIndexError,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    is_ignored,
    make_index,
    parse_index,
    validate_ignore,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def entry(path: str, sha: str = SHA_A, size: int = 1, mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha, size, mode)


class IndexEntryTest(unittest.TestCase):
    def test_valid_entry_renders_canonical_line(self) -> None:
        self.assertEqual(
            entry("dir/file name.txt", size=12, mode=0o755).to_line(),
            f"{SHA_A} 0755 12 dir/file name.txt",
        )

    def test_boundary_values_accepted(self) -> None:
        self.assertEqual(entry("x", size=0, mode=0).to_line(), f"{SHA_A} 0000 0 x")
        self.assertEqual(entry("x", mode=0o7777).mode, 0o7777)

    def test_invalid_paths_rejected(self) -> None:
        bad = [
            "", "/abs", "a//b", "a/", "./a", "a/./b", "../a", "a/..",
            "a\\b", "a\nb", "a\tb", "a\x00b", " a", "a ", 7, None,
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                entry(path)  # type: ignore[arg-type]

    def test_invalid_digests_rejected(self) -> None:
        for sha in ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, SHA_A + "\n", None]:
            with self.subTest(sha=sha), self.assertRaises(DigestIndexError):
                entry("x", sha=sha)  # type: ignore[arg-type]

    def test_invalid_sizes_and_modes_rejected(self) -> None:
        for size in [-1, True, 1.0, "1", None]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                entry("x", size=size)  # type: ignore[arg-type]
        for mode in [-1, 0o10000, False, 0.5, "644"]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                entry("x", mode=mode)  # type: ignore[arg-type]


class DigestIndexTest(unittest.TestCase):
    def test_empty_index(self) -> None:
        index = DigestIndex()
        self.assertEqual(len(index), 0)
        self.assertEqual(index.to_text(), "")
        self.assertEqual(make_index([]), index)

    def test_make_index_sorts_entries(self) -> None:
        index = make_index([entry("b"), entry("a/z"), entry("a")])
        self.assertEqual([e.path for e in index.entries], ["a", "a/z", "b"])

    def test_duplicate_and_unsorted_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index([entry("a"), entry("a", sha=SHA_B)])
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("b"), entry("a")))
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            make_index(["a"])  # type: ignore[list-item]


class ParseIndexTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        index = make_index([entry("b c", SHA_B, 0, 0o600), entry("a/x", SHA_A, 99, 0o755)])
        text = index.to_text()
        self.assertEqual(text, f"{SHA_A} 0755 99 a/x\n{SHA_B} 0600 0 b c")
        self.assertEqual(parse_index(text), index)

    def test_empty_text_is_empty_index(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_malformed_text_rejected(self) -> None:
        line = f"{SHA_A} 0644 1 x"
        bad = [
            line + "\n",
            "\n" + line,
            line + "\n\n" + f"{SHA_B} 0644 1 y",
            "\n",
            f"{SHA_A}  0644 1 x",
            f"{SHA_A} 644 1 x",
            f"{SHA_A} 0844 1 x",
            f"{SHA_A} 10644 1 x",
            f"{SHA_A} 0644 01 x",
            f"{SHA_A} 0644 -1 x",
            f"{SHA_A} 0644 1",
            f"{SHA_A} 0644 1 ",
            f"{SHA_A} 0644 1 x ",
            f"{SHA_A.upper()} 0644 1 x",
            f"{SHA_A} 0644 1 /x",
            f"{SHA_A} 0644 1 a/../x",
            f"{SHA_A} 0644 1 x\r",
            line + "\n" + line,
            f"{SHA_A} 0644 1 y\n{SHA_A} 0644 1 x",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]

    def test_error_names_line_number(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(f"{SHA_A} 0644 1 x\nbogus")


class IgnoreTest(unittest.TestCase):
    def test_segment_globs_match_at_any_depth(self) -> None:
        self.assertTrue(is_ignored("a/b/c.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("pkg/__pycache__/m.py", ["__pycache__"]))
        self.assertFalse(is_ignored("a/b/c.py", ["*.pyc"]))

    def test_path_globs_match_full_path_or_parent(self) -> None:
        self.assertTrue(is_ignored("build/out/x", ["build/out"]))
        self.assertTrue(is_ignored("docs/a.md", ["docs/*.md"]))
        self.assertFalse(is_ignored("src/docs/a.md", ["docs/*.md"]))

    def test_empty_patterns_ignore_nothing(self) -> None:
        self.assertFalse(is_ignored("a", []))

    def test_invalid_patterns_rejected(self) -> None:
        for patterns in ["*.pyc", [""], ["  "], [" x"], ["x\n"], [None], 5]:
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                validate_ignore(patterns)  # type: ignore[arg-type]

    def test_invalid_path_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("/a", ["*"])


class BuildIndexTest(unittest.TestCase):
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
        self.write("b.txt", b"hello", 0o600)
        self.write("a/run.sh", b"", 0o755)
        index = build_index(self.root)
        self.assertEqual(
            index.entries,
            (
                IndexEntry("a/run.sh", hashlib.sha256(b"").hexdigest(), 0, 0o755),
                IndexEntry("b.txt", hashlib.sha256(b"hello").hexdigest(), 5, 0o600),
            ),
        )
        self.assertEqual(build_index(str(self.root)), index)

    def test_ignore_globs_prune_files_and_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("node_modules/x/y.js", b"n")
        self.write("build/out/z", b"z")
        self.write("build/keep", b"b")
        index = build_index(self.root, ignore=["*.pyc", "node_modules", "build/out"])
        self.assertEqual([e.path for e in index.entries], ["build/keep", "keep.py"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_skipped(self) -> None:
        self.write("real", b"r")
        os.symlink(self.root / "real", self.root / "link")
        self.assertEqual([e.path for e in build_index(self.root).entries], ["real"])

    def test_invalid_root_and_ignore_rejected(self) -> None:
        self.write("file", b"f")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")  # type: ignore[arg-type]


class DiffIndexesTest(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        index = make_index([entry("a")])
        self.assertTrue(diff_indexes(index, index).identical)
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)

    def test_added_removed_modified(self) -> None:
        old = make_index([entry("keep"), entry("gone", SHA_B), entry("edit", SHA_A)])
        new = make_index([entry("keep"), entry("new", SHA_C), entry("edit", SHA_A, 2)])
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_mode_changes(self) -> None:
        old = make_index([entry("a", mode=0o644), entry("b", mode=0o644)])
        new = make_index([entry("a", mode=0o755), entry("b", SHA_B, mode=0o600)])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.mode_changed,
            (ModeChange("a", 0o644, 0o755), ModeChange("b", 0o644, 0o600)),
        )
        self.assertEqual(diff.modified, ("b",))
        unchecked = diff_indexes(old, new, check_modes=False)
        self.assertEqual(unchecked.mode_changed, ())
        self.assertEqual(unchecked.modified, ("b",))

    def test_rename_pairing_is_deterministic(self) -> None:
        old = make_index([entry("old2"), entry("old1"), entry("solo", SHA_B)])
        new = make_index([entry("new3"), entry("new1", mode=0o755), entry("new2")])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (
                Rename("old1", "new1", SHA_A, 0o644, 0o755),
                Rename("old2", "new2", SHA_A, 0o644, 0o644),
            ),
        )
        self.assertEqual(diff.added, ("new3",))
        self.assertEqual(diff.removed, ("solo",))

    def test_rename_requires_same_size(self) -> None:
        diff = diff_indexes(make_index([entry("a", size=1)]), make_index([entry("b", size=2)]))
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("b",), ("a",), ()))

    def test_rename_detection_can_be_disabled(self) -> None:
        diff = diff_indexes(make_index([entry("a")]), make_index([entry("b")]), detect_renames=False)
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("b",), ("a",), ()))

    def test_invalid_arguments_rejected(self) -> None:
        index = DigestIndex()
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, ())  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, index, check_modes=1)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(index, index, detect_renames=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
